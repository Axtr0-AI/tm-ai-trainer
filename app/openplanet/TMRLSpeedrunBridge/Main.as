// TMRL Speedrun Bridge
//
// Read-only telemetry bridge for local/private reinforcement-learning research. Analog
// control remains in a separate Windows actuator because Openplanet does not provide a
// stable public API for injecting player controls.
//
// Wire format: little-endian <6I44f>, exactly 200 bytes. See docs/PROTOCOL.md.

[Setting category="TMRL Speedrun" name="Telemetry enabled"]
bool S_Enabled = true;

[Setting category="TMRL Speedrun" name="Loopback TCP port" min=1024 max=65535]
uint S_Port = 8477;

const uint MAGIC = 0x31524D54; // bytes "TMR1" on little-endian hosts
const uint PROTOCOL_VERSION = 1;
const uint PACKET_SIZE = 200;

uint g_Sequence = 0;
uint g_SessionId = 0;
string g_MapUid = "";
uint g_MapUidFingerprint = 0;
CGameCtnChallenge@ g_RootMap = null;
bool g_MapSessionInitialized = false;

uint MapUidFingerprint(const string &in value)
{
    // FNV-1a truncated to 24 bits so the value remains exact in its float32 wire slot.
    // Trackmania map UIDs are ASCII. This is an identity aid, not a cryptographic digest.
    if (value.Length == 0) return 0;
    uint hash = 2166136261;
    for (uint i = 0; i < value.Length; i++) {
        hash ^= uint(value[i]);
        hash *= 16777619;
    }
    return hash & 0x00FFFFFF;
}

void RefreshMapSession(CTrackMania@ app)
{
    CGameCtnChallenge@ rootMap = app.RootMap;
    string mapUid = "";
    if (rootMap !is null && rootMap.MapInfo !is null) {
        mapUid = rootMap.MapInfo.MapUid;
    }
    bool mapObjectChanged = !g_MapSessionInitialized || rootMap !is g_RootMap;
    if (!mapObjectChanged && mapUid == g_MapUid) return;

    @g_RootMap = rootMap;
    g_MapSessionInitialized = true;
    g_MapUid = mapUid;
    g_MapUidFingerprint = MapUidFingerprint(mapUid);
    // A normal race restart on the same RootMap keeps the session ID. Leaving, changing, or
    // reloading the map object does not. Python can therefore reject those transitions as a
    // successful player-run restart.
    g_SessionId = g_SessionId * 1664525 + 1013904223;
    print("Map session changed: uid='" + mapUid + "', fingerprint="
        + g_MapUidFingerprint + ", session=" + g_SessionId);
}

int LocalRaceTime(CTrackMania@ app, CSmScriptPlayer@ api)
{
    // CurrentRaceTime has been observed stuck at zero in current local TM2020. Openplanet's
    // installed NoRespawnTimer uses these public clocks: the rules clock for solo and the
    // playground client clock online. This bridge is validated for local/private use only.
    CSmArenaRulesMode@ rules = cast<CSmArenaRulesMode>(app.PlaygroundScript);
    if (rules !is null) {
        int now = int(rules.Now);
        return now - api.StartTime;
    }
    if (app.Network !is null && app.Network.PlaygroundClientScriptAPI !is null) {
        int now = app.Network.PlaygroundClientScriptAPI.GameTime;
        return now - api.StartTime;
    }
    return api.CurrentRaceTime;
}

void AppendBool(MemoryBuffer@ buf, bool value)
{
    buf.Write(value ? 1.0f : 0.0f);
}

void AppendVec3(MemoryBuffer@ buf, const vec3 &in value)
{
    buf.Write(value.x);
    buf.Write(value.y);
    buf.Write(value.z);
}

void WriteHeader(MemoryBuffer@ buf)
{
    buf.Write(MAGIC);
    buf.Write(PROTOCOL_VERSION);
    buf.Write(PACKET_SIZE);
    buf.Write(g_Sequence++);
    buf.Write(uint(Time::Now));
    buf.Write(g_SessionId);
}

void WriteInvalidPacket(MemoryBuffer@ buf)
{
    // v0.1.4 keeps a deliberately tiny lifecycle attestation when the vehicle/entity
    // payload is unavailable. This is not a valid observation and can never acknowledge
    // controls or enter replay. It only lets the guarded Windows lifecycle code distinguish
    // the exact Finish UI from an unrelated same-map menu before considering one Enter
    // activation. If any required public object is unavailable, its field remains zero and
    // the Python gate fails closed.
    uint raceState = 0;
    bool finished = false;
    int startTime = 0;
    CTrackMania@ app = cast<CTrackMania>(GetApp());
    if (app !is null) {
        RefreshMapSession(app);
        CSmArenaClient@ playground = cast<CSmArenaClient>(app.CurrentPlayground);
        if (playground !is null && playground.GameTerminals.Length > 0) {
            raceState = uint(playground.GameTerminals[0].UISequence_Current);
            finished = raceState
                == uint(SGamePlaygroundUIConfig::EUISequence::Finish);
            CSmPlayer@ player = cast<CSmPlayer>(playground.GameTerminals[0].GUIPlayer);
            if (player !is null) {
                CSmScriptPlayer@ api = cast<CSmScriptPlayer>(player.ScriptAPI);
                if (api !is null) startTime = api.StartTime;
            }
        }
    }

    buf.Seek(0, 0);
    WriteHeader(buf);
    buf.Write(0.0f); // valid
    for (uint i = 1; i < 29; i++) buf.Write(0.0f);
    AppendBool(buf, finished);                 // payload 29: Finish UI attestation
    buf.Write(float(raceState));               // payload 30: current EUISequence
    for (uint i = 31; i < 35; i++) buf.Write(0.0f);
    buf.Write(float(startTime));                // payload 35: same-race identity
    for (uint i = 36; i < 43; i++) buf.Write(0.0f);
    buf.Write(float(g_MapUidFingerprint));      // payload 43: same-map identity
    buf.Seek(0, 0);
}

bool TryWriteTelemetryPacket(MemoryBuffer@ buf)
{
    CTrackMania@ app = cast<CTrackMania>(GetApp());
    if (app is null) return false;
    RefreshMapSession(app);

    CSmArenaClient@ playground = cast<CSmArenaClient>(app.CurrentPlayground);
    if (playground is null || playground.GameTerminals.Length == 0) return false;

    // Match Openplanet's bundled VehicleState player-selection convention for TM2020.
    // GUIPlayer identifies the viewed player; the guarded diagnostic requires a solo/local
    // session where that viewed player is the local car.
    CSmPlayer@ player = cast<CSmPlayer>(playground.GameTerminals[0].GUIPlayer);
    if (player is null) return false;

    CSmScriptPlayer@ api = cast<CSmScriptPlayer>(player.ScriptAPI);
    if (api is null || !api.IsEntityStateAvailable) return false;
    CSmArenaScore@ score = player.Score;
    if (score is null) return false;

    // CSmScriptPlayer's input fields can remain at their default values in local TM2020
    // play. Require VehicleState's accepted-input view rather than emitting a valid packet
    // with a potentially stale fallback. A transiently unavailable state becomes a normal
    // invalid heartbeat and cannot acknowledge an action or final neutral state.
    CSceneVehicleVisState@ vehicleState = VehicleState::ViewingPlayerState();
    if (vehicleState is null) return false;
    float inputSteer = vehicleState.InputSteer;
    float inputGas = vehicleState.InputGasPedal;
    bool inputBraking = vehicleState.InputIsBraking;
    // SpawnStatus was observed stuck at NotSpawned in a live local v0.1.2 capture. The
    // installed SplitSpeeds plugin independently uses Post == CarDriver as the run/car
    // boundary, so correct that stale value only when entity state and VehicleState are also
    // present (both are requirements for reaching this point).
    auto effectiveSpawnStatus = api.SpawnStatus;
    if (api.Post == CSmScriptPlayer::EPost::CarDriver) {
        effectiveSpawnStatus = CSmScriptPlayer::ESpawnStatus::Spawned;
    } else if (effectiveSpawnStatus == CSmScriptPlayer::ESpawnStatus::Spawned) {
        effectiveSpawnStatus = CSmScriptPlayer::ESpawnStatus::NotSpawned;
    }

    auto raceState = playground.GameTerminals[0].UISequence_Current;
    // Installed plugins use the Finish sequence as the strongest public finish boundary.
    // EndRound is also used by non-finish transitions, and no installed plugin was found
    // treating EndTime alone as authoritative, so both remain non-terminal here.
    bool finished = raceState == SGamePlaygroundUIConfig::EUISequence::Finish;

    buf.Seek(0, 0);
    WriteHeader(buf);
    buf.Write(1.0f); // valid
    buf.Write(float(LocalRaceTime(app, api)));
    AppendVec3(buf, api.Position);
    AppendVec3(buf, api.Velocity);
    AppendVec3(buf, api.LeftDirection);
    AppendVec3(buf, api.UpDirection);
    AppendVec3(buf, api.AimDirection);
    buf.Write(api.Speed);
    buf.Write(api.Distance);
    buf.Write(inputSteer);
    buf.Write(inputGas);
    AppendBool(buf, inputBraking);
    buf.Write(api.EngineRpm);
    buf.Write(float(api.EngineCurGear));
    buf.Write(float(api.WheelsContactCount));
    buf.Write(float(api.WheelsSkiddingCount));
    buf.Write(float(api.RaceWaypointTimes.Length));
    buf.Write(float(api.CurrentLapNumber));
    // CurrentRaceRespawns shares the stale ScriptAPI lifecycle path. NbRespawnsRequested is
    // the public score field used by the installed NoRespawnTimer plugin.
    buf.Write(float(score.NbRespawnsRequested));
    AppendBool(buf, finished);
    buf.Write(float(raceState));
    AppendBool(buf, api.IsTouchingGround);
    AppendBool(buf, api.IsInAir);
    AppendBool(buf, api.IsInWater);
    AppendBool(buf, api.IsInOffZone);
    buf.Write(float(api.StartTime));
    buf.Write(float(api.EndTime));
    buf.Write(float(api.CurrentLapTime));
    buf.Write(float(api.SkiddingDuration));
    buf.Write(api.SkiddingDistance);
    buf.Write(float(api.FlyingDuration));
    buf.Write(api.FlyingDistance);
    buf.Write(float(effectiveSpawnStatus));
    buf.Write(float(g_MapUidFingerprint)); // formerly reserved; exact 24-bit integer
    buf.Seek(0, 0);
    return true;
}

void Main()
{
    // Distinguishes a game/plugin restart from the uint sequence wrapping. RefreshMapSession
    // advances it again whenever the RootMap UID changes.
    g_SessionId = uint(Time::Now) ^ 0xA17E4B31;

    while (true) {
        while (!S_Enabled) sleep(250);

        auto server = Net::Socket();
        // Net::Socket::Listen takes uint16 in Openplanet 1.29.5. Keep the
        // setting as uint (the supported scalar setting type) and narrow only
        // after the annotation has constrained it to the valid port range.
        if (!server.Listen("127.0.0.1", uint16(S_Port))) {
            warn("Could not listen on 127.0.0.1:" + S_Port + ". Retrying.");
            sleep(1000);
            continue;
        }

        while (S_Enabled && !server.IsReady()) yield();
        if (!S_Enabled) {
            server.Close();
            continue;
        }
        print("Telemetry ready on 127.0.0.1:" + S_Port);

        while (S_Enabled) {
            auto client = server.Accept();
            if (client is null) {
                yield();
                continue;
            }

            print("Telemetry client connected");
            MemoryBuffer@ buf = MemoryBuffer(0);
            bool connected = true;
            while (S_Enabled && connected) {
                if (!TryWriteTelemetryPacket(buf)) WriteInvalidPacket(buf);
                connected = client.Write(buf);
                yield(); // one packet per rendered/game frame
            }
            client.Close();
            print("Telemetry client disconnected");
        }
        server.Close();
    }
}
