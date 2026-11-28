// TMRL Kill Blocks
//
// Shows the AI's kill blocks in the game and lets the player move and size them there.
// A kill block is a box where a headless training race ends if the car drives in (see
// src/tmrl_speedrun/kill_blocks.py). This plugin only draws and edits boxes: it does not
// touch the car, the race or anything the game sends anywhere.
//
// The blocks of a map are kept in this plugin's storage folder as <map uid>.json. The
// control panel reads that file and writes it when blocks are changed there, so both show
// the same blocks.
//
// With the Openplanet overlay open (F3): click a block's name to pick it, drag the round
// handles to move it and the square ones to size it. The window (Plugins menu) has the
// exact numbers, the direction, and buttons to add (at the car, or in front of the camera
// for use with a free camera) and delete.

[Setting category="TMRL Kill Blocks" name="Show kill blocks in the game"]
bool S_Show = true;

[Setting category="TMRL Kill Blocks" name="Show the kill block window"]
bool S_Window = true;

const float MIN_SIZE = 2.0f;
const float MAX_SIZE = 2000.0f;
const float HANDLE_PIXELS = 11.0f;
const uint MAX_BLOCKS = 32;

class KillBlock
{
    string name = "Block";
    vec3 center = vec3(0, 0, 0);
    float length = 32.0f;
    float width = 32.0f;
    float height = 16.0f;
    float heading = 0.0f; // degrees: 0 along +z, 90 along +x

    vec3 Along() const
    {
        float a = Math::ToRad(heading);
        return vec3(Math::Sin(a), 0, Math::Cos(a));
    }

    vec3 Across() const
    {
        float a = Math::ToRad(heading);
        return vec3(Math::Cos(a), 0, -Math::Sin(a));
    }
}

array<KillBlock@> g_Blocks;
string g_MapUid = "";
string g_FileText = "";   // what the map's file held when it was last read or written
int g_Selected = -1;
bool g_Dirty = false;
uint64 g_DirtySince = 0;
uint64 g_NextFileCheck = 0;
string g_Note = "";
string g_CarInside = ""; // the block the car is in now, if any

// Dragging: handle 0..2 moves along the block's length, up and width; 3..5 sizes them.
int g_Drag = -1;
vec2 g_DragMouse = vec2(0, 0);

// ---------------------------------------------------------------- the map and its file

string CurrentMapUid()
{
    CTrackMania@ app = cast<CTrackMania>(GetApp());
    if (app is null) return "";
    CGameCtnChallenge@ map = app.RootMap;
    if (map is null || map.MapInfo is null) return "";
    return map.MapInfo.MapUid;
}

string MapFile()
{
    return IO::FromStorageFolder(g_MapUid + ".json");
}

string ReadFileText(const string &in path)
{
    if (!IO::FileExists(path)) return "";
    IO::File f(path, IO::FileMode::Read);
    string text = f.ReadToEnd();
    f.Close();
    return text;
}

float Limit(float value, float low, float high)
{
    if (value < low) return low;
    if (value > high) return high;
    return value;
}

void LoadBlocks()
{
    while (g_Blocks.Length > 0) g_Blocks.RemoveAt(g_Blocks.Length - 1);
    g_Selected = -1;
    g_Drag = -1;
    g_Dirty = false;
    g_FileText = "";
    if (g_MapUid == "") return;
    string text = ReadFileText(MapFile());
    g_FileText = text;
    if (text == "") return;
    Json::Value@ root = Json::Parse(text);
    if (root is null || root.GetType() != Json::Type::Object || !root.HasKey("blocks")) return;
    Json::Value@ list = root["blocks"];
    if (list.GetType() != Json::Type::Array) return;
    for (uint i = 0; i < list.Length && g_Blocks.Length < MAX_BLOCKS; i++) {
        Json::Value@ entry = list[i];
        if (entry.GetType() != Json::Type::Object) continue;
        if (!entry.HasKey("x") || !entry.HasKey("y") || !entry.HasKey("z")) continue;
        KillBlock@ block = KillBlock();
        if (entry.HasKey("name")) block.name = string(entry["name"]);
        block.center = vec3(float(entry["x"]), float(entry["y"]), float(entry["z"]));
        if (entry.HasKey("length_m")) block.length = Limit(float(entry["length_m"]), MIN_SIZE, MAX_SIZE);
        if (entry.HasKey("width_m")) block.width = Limit(float(entry["width_m"]), MIN_SIZE, MAX_SIZE);
        if (entry.HasKey("height_m")) block.height = Limit(float(entry["height_m"]), MIN_SIZE, MAX_SIZE);
        if (entry.HasKey("heading_deg")) block.heading = float(entry["heading_deg"]);
        g_Blocks.InsertLast(block);
    }
    if (g_Blocks.Length > 0) g_Selected = 0;
}

void SaveBlocks()
{
    g_Dirty = false;
    if (g_MapUid == "") return;
    string folder = IO::FromStorageFolder("");
    if (!IO::FolderExists(folder)) IO::CreateFolder(folder);
    Json::Value root = Json::Object();
    root["schema_version"] = 1;
    root["map_uid"] = g_MapUid;
    Json::Value list = Json::Array();
    for (uint i = 0; i < g_Blocks.Length; i++) {
        KillBlock@ block = g_Blocks[i];
        Json::Value entry = Json::Object();
        entry["name"] = block.name;
        entry["x"] = block.center.x;
        entry["y"] = block.center.y;
        entry["z"] = block.center.z;
        entry["length_m"] = block.length;
        entry["width_m"] = block.width;
        entry["height_m"] = block.height;
        entry["heading_deg"] = block.heading;
        list.Add(entry);
    }
    root["blocks"] = list;
    Json::ToFile(MapFile(), root, true);
    g_FileText = ReadFileText(MapFile());
}

void Changed()
{
    g_Dirty = true;
    g_DirtySince = Time::Now;
}

// ---------------------------------------------------------------- the car and new blocks

bool CarPose(vec3 &out position, vec3 &out forward)
{
    CTrackMania@ app = cast<CTrackMania>(GetApp());
    if (app is null) return false;
    CSmArenaClient@ playground = cast<CSmArenaClient>(app.CurrentPlayground);
    if (playground is null || playground.GameTerminals.Length == 0) return false;
    CSmPlayer@ player = cast<CSmPlayer>(playground.GameTerminals[0].GUIPlayer);
    if (player is null) return false;
    CSmScriptPlayer@ api = cast<CSmScriptPlayer>(player.ScriptAPI);
    if (api is null) return false;
    position = api.Position;
    forward = api.AimDirection;
    return true;
}

float HeadingOf(const vec3 &in forward)
{
    float flat = Math::Sqrt(forward.x * forward.x + forward.z * forward.z);
    if (flat < 0.0001f) return 0.0f;
    float angle = Math::Asin(Limit(forward.x / flat, -1.0f, 1.0f)) * 180.0f / Math::PI;
    if (forward.z < 0) angle = 180.0f - angle;
    if (angle < 0) angle += 360.0f;
    return angle;
}

string NextName()
{
    for (uint number = 1; number <= MAX_BLOCKS + 1; number++) {
        string name = "Block " + number;
        bool taken = false;
        for (uint i = 0; i < g_Blocks.Length; i++) {
            if (g_Blocks[i].name == name) taken = true;
        }
        if (!taken) return name;
    }
    return "Block";
}

void PlaceAtCar(KillBlock@ block)
{
    vec3 position;
    vec3 forward;
    if (!CarPose(position, forward)) {
        g_Note = "No car: be in a race on the map.";
        return;
    }
    // The block reaches 3 m under the car, so the road it stands on is inside.
    block.center = vec3(position.x, position.y - 3.0f + block.height / 2.0f, position.z);
    block.heading = HeadingOf(forward);
    g_Note = "";
    Changed();
}

// Where the camera is and which way it looks. The way it looks is read off the camera's
// projection: the depth it gives a point grows fastest straight behind the camera.
bool CameraPose(vec3 &out position, vec3 &out forward)
{
    if (Camera::GetCurrent() is null) return false;
    position = Camera::GetCurrentPosition();
    mat4 projection = Camera::GetProjectionMatrix();
    vec4 here = projection * position;
    vec4 alongX = projection * (position + vec3(1, 0, 0));
    vec4 alongY = projection * (position + vec3(0, 1, 0));
    vec4 alongZ = projection * (position + vec3(0, 0, 1));
    vec3 behind = vec3(alongX.w - here.w, alongY.w - here.w, alongZ.w - here.w);
    float size = behind.Length();
    if (size < 0.000001f) return false;
    forward = behind * (-1.0f / size);
    return true;
}

// How far in front of the camera a block is put: near enough to see all of it at once.
const float CAMERA_REACH = 30.0f;

void PlaceAtCamera(KillBlock@ block)
{
    vec3 position;
    vec3 forward;
    if (!CameraPose(position, forward)) {
        g_Note = "No view of the map to place it in.";
        return;
    }
    block.center = position + forward * CAMERA_REACH;
    block.heading = HeadingOf(forward);
    g_Note = "";
    Changed();
}

KillBlock@ NewBlock()
{
    if (g_Blocks.Length >= MAX_BLOCKS) {
        g_Note = "A map can have at most " + MAX_BLOCKS + " kill blocks.";
        return null;
    }
    KillBlock@ block = KillBlock();
    block.name = NextName();
    g_Blocks.InsertLast(block);
    g_Selected = int(g_Blocks.Length) - 1;
    Changed();
    return block;
}

void AddAtCar()
{
    vec3 position;
    vec3 forward;
    if (!CarPose(position, forward)) {
        g_Note = "No car: be in a race on the map.";
        return;
    }
    KillBlock@ block = NewBlock();
    if (block !is null) PlaceAtCar(block);
}

void AddAtCamera()
{
    vec3 position;
    vec3 forward;
    if (!CameraPose(position, forward)) {
        g_Note = "No view of the map to place it in.";
        return;
    }
    KillBlock@ block = NewBlock();
    if (block !is null) PlaceAtCamera(block);
}

// ---------------------------------------------------------------- drawing in the world

// Draws the part of a line between two points of the world that is in front of the camera.
void WorldLine(vec3 a, vec3 b)
{
    bool behindA = Camera::IsBehind(a);
    bool behindB = Camera::IsBehind(b);
    if (behindA && behindB) return;
    if (behindA || behindB) {
        // Shorten the line from the end behind the camera until that end is in front.
        vec3 front = behindA ? b : a;
        vec3 back = behindA ? a : b;
        for (int i = 0; i < 10; i++) {
            vec3 middle = (front + back) * 0.5f;
            if (Camera::IsBehind(middle)) back = middle;
            else front = middle;
        }
        a = behindA ? front : a;
        b = behindA ? b : front;
        if (Camera::IsBehind(a) || Camera::IsBehind(b)) return;
    }
    vec3 from = Camera::ToScreen(a);
    vec3 to = Camera::ToScreen(b);
    nvg::BeginPath();
    nvg::MoveTo(from.xy);
    nvg::LineTo(to.xy);
    nvg::Stroke();
}

vec3 Corner(KillBlock@ block, float along, float up, float across)
{
    return block.center
        + block.Along() * (along * block.length / 2.0f)
        + vec3(0, 1, 0) * (up * block.height / 2.0f)
        + block.Across() * (across * block.width / 2.0f);
}

// What is drawn is laid over the game's picture, so the map's own walls and roads cannot
// hide a box. To still show where a box is, it is drawn as a solid: see-through faces, the
// edges on its far side dim, a grid on its floor, and it changes colour while the car is
// inside it.

vec3 AxisOf(KillBlock@ block, int axis)
{
    if (axis == 0) return block.Along();
    if (axis == 1) return vec3(0, 1, 0);
    return block.Across();
}

float HalfOf(KillBlock@ block, int axis)
{
    if (axis == 0) return block.length / 2.0f;
    if (axis == 1) return block.height / 2.0f;
    return block.width / 2.0f;
}

// Whether the face on one side of the box (sign -1 or 1 along an axis) faces the camera.
bool FaceTowardsCamera(KillBlock@ block, int axis, int sign)
{
    vec3 normal = AxisOf(block, axis) * float(sign);
    vec3 toCamera = Camera::GetCurrentPosition() - (block.center + normal * HalfOf(block, axis));
    return normal.x * toCamera.x + normal.y * toCamera.y + normal.z * toCamera.z > 0;
}

// The corner of a face: the face is on side `sign` of `axis`; s and t (-1 or 1) run along
// the other two axes.
vec3 FaceCorner(KillBlock@ block, int axis, int sign, float s, float t)
{
    if (axis == 0) return Corner(block, sign, s, t);
    if (axis == 1) return Corner(block, s, sign, t);
    return Corner(block, s, t, sign);
}

void FillFace(KillBlock@ block, int axis, int sign, const vec4 &in color)
{
    vec3 a = FaceCorner(block, axis, sign, -1, -1);
    vec3 b = FaceCorner(block, axis, sign, 1, -1);
    vec3 c = FaceCorner(block, axis, sign, 1, 1);
    vec3 d = FaceCorner(block, axis, sign, -1, 1);
    // A face that reaches behind the camera cannot be filled as one shape: its edges
    // are still drawn.
    if (Camera::IsBehind(a) || Camera::IsBehind(b) || Camera::IsBehind(c) || Camera::IsBehind(d)) return;
    nvg::BeginPath();
    nvg::MoveTo(Camera::ToScreen(a).xy);
    nvg::LineTo(Camera::ToScreen(b).xy);
    nvg::LineTo(Camera::ToScreen(c).xy);
    nvg::LineTo(Camera::ToScreen(d).xy);
    nvg::ClosePath();
    nvg::FillColor(color);
    nvg::Fill();
}

// A car is more than its middle point: its body reaches about this far to either side.
// Training counts a block as entered when the body touches it (sideways and lengthways,
// not in height), so the same is shown here.
const float CAR_REACH = 1.2f;

bool Contains(KillBlock@ block, const vec3 &in point)
{
    vec3 offset = point - block.center;
    if (Math::Abs(offset.y) > block.height / 2.0f) return false;
    vec3 along = block.Along();
    vec3 across = block.Across();
    float alongDistance = offset.x * along.x + offset.z * along.z;
    float acrossDistance = offset.x * across.x + offset.z * across.z;
    return Math::Abs(alongDistance) <= block.length / 2.0f + CAR_REACH
        && Math::Abs(acrossDistance) <= block.width / 2.0f + CAR_REACH;
}

void EdgeStyle(bool towards, bool chosen, const vec3 &in color)
{
    if (towards) {
        nvg::StrokeWidth(chosen ? 3.0f : 2.0f);
        nvg::StrokeColor(vec4(color.x, color.y, color.z, 1.0f));
    } else {
        nvg::StrokeWidth(1.0f);
        nvg::StrokeColor(vec4(color.x, color.y, color.z, 0.3f));
    }
}

void DrawBlock(KillBlock@ block, bool chosen, bool carInside)
{
    vec3 color = carInside ? vec3(1.0f, 0.9f, 0.2f) : vec3(1.0f, 0.3f, 0.3f);
    // Faces: the far ones first, then the near ones over them.
    for (int pass = 0; pass < 2; pass++) {
        for (int axis = 0; axis < 3; axis++) {
            for (int sign = -1; sign <= 1; sign += 2) {
                bool towards = FaceTowardsCamera(block, axis, sign);
                if (towards != (pass == 1)) continue;
                float alpha = towards ? (chosen ? 0.16f : 0.11f) : 0.06f;
                if (carInside) alpha += 0.10f;
                FillFace(block, axis, sign, vec4(color.x, color.y, color.z, alpha));
            }
        }
    }
    // A grid on the floor of the box shows what ground it covers.
    nvg::StrokeWidth(1.0f);
    nvg::StrokeColor(vec4(color.x, color.y, color.z, 0.35f));
    int alongLines = int(Limit(block.length / 8.0f, 2.0f, 12.0f));
    for (int i = 1; i < alongLines; i++) {
        float at = -1.0f + 2.0f * float(i) / float(alongLines);
        WorldLine(Corner(block, at, -1, -1), Corner(block, at, -1, 1));
    }
    int acrossLines = int(Limit(block.width / 8.0f, 2.0f, 12.0f));
    for (int i = 1; i < acrossLines; i++) {
        float at = -1.0f + 2.0f * float(i) / float(acrossLines);
        WorldLine(Corner(block, -1, -1, at), Corner(block, 1, -1, at));
    }
    // Edges: an edge is on the near side if either face it joins faces the camera.
    for (int s = -1; s <= 1; s += 2) {
        for (int t = -1; t <= 1; t += 2) {
            EdgeStyle(FaceTowardsCamera(block, 1, s) || FaceTowardsCamera(block, 2, t), chosen, color);
            WorldLine(Corner(block, -1, s, t), Corner(block, 1, s, t));
            EdgeStyle(FaceTowardsCamera(block, 0, s) || FaceTowardsCamera(block, 2, t), chosen, color);
            WorldLine(Corner(block, s, -1, t), Corner(block, s, 1, t));
            EdgeStyle(FaceTowardsCamera(block, 0, s) || FaceTowardsCamera(block, 1, t), chosen, color);
            WorldLine(Corner(block, s, t, -1), Corner(block, s, t, 1));
        }
    }
    if (!Camera::IsBehind(block.center)) {
        vec3 at = Camera::ToScreen(block.center);
        nvg::FontSize(chosen ? 18.0f : 15.0f);
        nvg::TextAlign(nvg::Align::Center | nvg::Align::Middle);
        nvg::FillColor(carInside ? vec4(1.0f, 0.95f, 0.4f, 1.0f) : vec4(1.0f, 1.0f, 1.0f, chosen ? 1.0f : 0.8f));
        nvg::Text(at.xy, carInside ? block.name + " (car inside)" : block.name);
    }
}

// The direction a handle moves in, and the point of the world it is drawn at.
vec3 HandleAxis(KillBlock@ block, int handle)
{
    int axis = handle % 3;
    if (axis == 0) return block.Along();
    if (axis == 1) return vec3(0, 1, 0);
    return block.Across();
}

float HandleReach(KillBlock@ block, int handle)
{
    int axis = handle % 3;
    float half = axis == 0 ? block.length / 2.0f : (axis == 1 ? block.height / 2.0f : block.width / 2.0f);
    if (handle >= 3) return half; // a size handle sits on the face
    // A move handle stands out from the face, further when the camera is far away.
    float away = (block.center - Camera::GetCurrentPosition()).Length();
    return half + Math::Max(3.0f, away * 0.08f);
}

vec3 HandlePoint(KillBlock@ block, int handle)
{
    return block.center + HandleAxis(block, handle) * HandleReach(block, handle);
}

vec4 HandleColor(int handle)
{
    int axis = handle % 3;
    if (axis == 0) return vec4(0.3f, 0.6f, 1.0f, 1.0f);
    if (axis == 1) return vec4(0.5f, 1.0f, 0.2f, 1.0f);
    return vec4(1.0f, 0.4f, 0.4f, 1.0f);
}

void DrawHandles(KillBlock@ block)
{
    for (int handle = 0; handle < 6; handle++) {
        vec3 point = HandlePoint(block, handle);
        if (Camera::IsBehind(point)) continue;
        vec4 color = HandleColor(handle);
        if (handle < 3) {
            nvg::StrokeWidth(2.0f);
            nvg::StrokeColor(color);
            WorldLine(block.center + HandleAxis(block, handle) * HandleReach(block, handle + 3), point);
        }
        vec3 at = Camera::ToScreen(point);
        float size = handle == g_Drag ? 9.0f : 7.0f;
        nvg::BeginPath();
        if (handle < 3) nvg::Circle(at.xy, size);
        else nvg::Rect(vec2(at.x - size, at.y - size), vec2(size * 2, size * 2));
        nvg::FillColor(color);
        nvg::Fill();
    }
}

void Render()
{
    if (!S_Show || g_MapUid == "" || g_Blocks.Length == 0) return;
    if (Camera::GetCurrent() is null) return; // no view of the map (a menu, or loading)
    vec3 car;
    vec3 carForward;
    bool haveCar = CarPose(car, carForward);
    g_CarInside = "";
    for (uint i = 0; i < g_Blocks.Length; i++) {
        bool inside = haveCar && Contains(g_Blocks[i], car);
        if (inside) g_CarInside = g_Blocks[i].name;
        DrawBlock(g_Blocks[i], int(i) == g_Selected, inside);
    }
    if (UI::IsOverlayShown() && g_Selected >= 0 && g_Selected < int(g_Blocks.Length)) {
        DrawHandles(g_Blocks[g_Selected]);
    }
}

// ---------------------------------------------------------------- the mouse

float Distance(const vec2 &in a, const vec2 &in b)
{
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    return Math::Sqrt(dx * dx + dy * dy);
}

UI::InputBlocking OnMouseButton(bool down, int button, int x, int y)
{
    if (button != 0) return UI::InputBlocking::DoNothing;
    if (!down) {
        if (g_Drag < 0) return UI::InputBlocking::DoNothing;
        g_Drag = -1;
        Changed();
        return UI::InputBlocking::Block;
    }
    if (!S_Show || !UI::IsOverlayShown() || g_MapUid == "") return UI::InputBlocking::DoNothing;
    if (Camera::GetCurrent() is null) return UI::InputBlocking::DoNothing;
    vec2 mouse = vec2(x, y);
    if (g_Selected >= 0 && g_Selected < int(g_Blocks.Length)) {
        KillBlock@ block = g_Blocks[g_Selected];
        for (int handle = 0; handle < 6; handle++) {
            vec3 point = HandlePoint(block, handle);
            if (Camera::IsBehind(point)) continue;
            if (Distance(mouse, Camera::ToScreen(point).xy) <= HANDLE_PIXELS) {
                g_Drag = handle;
                g_DragMouse = mouse;
                return UI::InputBlocking::Block;
            }
        }
    }
    // A click on a block's name picks that block.
    for (uint i = 0; i < g_Blocks.Length; i++) {
        if (Camera::IsBehind(g_Blocks[i].center)) continue;
        if (Distance(mouse, Camera::ToScreen(g_Blocks[i].center).xy) <= 16.0f) {
            g_Selected = int(i);
            return UI::InputBlocking::Block;
        }
    }
    return UI::InputBlocking::DoNothing;
}

void OnMouseMove(int x, int y)
{
    if (g_Drag < 0 || g_Selected < 0 || g_Selected >= int(g_Blocks.Length)) return;
    KillBlock@ block = g_Blocks[g_Selected];
    vec2 mouse = vec2(x, y);
    vec3 axis = HandleAxis(block, g_Drag);
    vec3 point = HandlePoint(block, g_Drag);
    if (Camera::IsBehind(point) || Camera::IsBehind(point + axis)) return;
    // How far the mouse moved along the way one metre of the handle's direction looks.
    vec2 metre = Camera::ToScreen(point + axis).xy - Camera::ToScreen(point).xy;
    float metreSquared = metre.x * metre.x + metre.y * metre.y;
    if (metreSquared < 0.01f) return; // the direction points at the camera: nothing to follow
    vec2 moved = mouse - g_DragMouse;
    float metres = (moved.x * metre.x + moved.y * metre.y) / metreSquared;
    metres = Limit(metres, -50.0f, 50.0f);
    g_DragMouse = mouse;
    if (g_Drag < 3) {
        block.center = block.center + axis * metres;
    } else {
        // The face under the handle moves; the opposite face stays where it is.
        int which = g_Drag % 3;
        float size = which == 0 ? block.length : (which == 1 ? block.height : block.width);
        float grown = Limit(size + metres, MIN_SIZE, MAX_SIZE);
        block.center = block.center + axis * ((grown - size) / 2.0f);
        if (which == 0) block.length = grown;
        else if (which == 1) block.height = grown;
        else block.width = grown;
    }
    g_Dirty = true;
    g_DirtySince = Time::Now;
}

// ---------------------------------------------------------------- the window

void RenderMenu()
{
    if (UI::MenuItem("TMRL Kill Blocks", "", S_Window)) {
        S_Window = !S_Window;
    }
}

void RenderInterface()
{
    if (!S_Window) return;
    UI::SetNextWindowSize(360, 0, UI::Cond::Appearing);
    if (UI::Begin("TMRL Kill Blocks", S_Window, UI::WindowFlags::NoCollapse | UI::WindowFlags::AlwaysAutoResize)) {
        if (g_MapUid == "") {
            UI::Text("Load a map to place kill blocks.");
        } else {
            UI::TextWrapped("A kill block ends the AI's training race, as in a crash, if it drives in. "
                + "They apply the next time training on this map starts.");
            S_Show = UI::Checkbox("Show them in the game", S_Show);
            if (UI::Button("Add at my car")) AddAtCar();
            UI::SameLine();
            if (UI::Button("Add at camera")) AddAtCamera();
            if (g_Note != "") UI::Text(g_Note);
            if (g_CarInside != "") UI::Text("\\$fd3Your car is inside " + g_CarInside);
            UI::Separator();
            for (uint i = 0; i < g_Blocks.Length; i++) {
                UI::PushID("block" + i);
                if (UI::Selectable(g_Blocks[i].name, int(i) == g_Selected)) g_Selected = int(i);
                UI::PopID();
            }
            if (g_Blocks.Length == 0) UI::Text("No kill blocks on this map yet.");
            if (g_Selected >= 0 && g_Selected < int(g_Blocks.Length)) {
                KillBlock@ block = g_Blocks[g_Selected];
                UI::Separator();
                string name = UI::InputText("Name", block.name);
                vec3 center = block.center;
                center.x = UI::InputFloat("Centre X", center.x, 1.0f);
                center.y = UI::InputFloat("Centre Y (height)", center.y, 1.0f);
                center.z = UI::InputFloat("Centre Z", center.z, 1.0f);
                float length = Limit(UI::InputFloat("Length (m)", block.length, 1.0f), MIN_SIZE, MAX_SIZE);
                float width = Limit(UI::InputFloat("Width (m)", block.width, 1.0f), MIN_SIZE, MAX_SIZE);
                float height = Limit(UI::InputFloat("Height (m)", block.height, 1.0f), MIN_SIZE, MAX_SIZE);
                float heading = UI::SliderFloat("Direction", block.heading, 0.0f, 360.0f);
                if (name != block.name || center.x != block.center.x || center.y != block.center.y
                    || center.z != block.center.z || length != block.length || width != block.width
                    || height != block.height || heading != block.heading) {
                    if (name != "") block.name = name;
                    block.center = center;
                    block.length = length;
                    block.width = width;
                    block.height = height;
                    block.heading = heading;
                    Changed();
                }
                if (UI::Button("Move to my car")) PlaceAtCar(block);
                UI::SameLine();
                if (UI::Button("Move to camera")) PlaceAtCamera(block);
                UI::SameLine();
                if (UI::Button("Delete")) {
                    g_Blocks.RemoveAt(uint(g_Selected));
                    if (g_Selected >= int(g_Blocks.Length)) g_Selected = int(g_Blocks.Length) - 1;
                    g_Drag = -1;
                    Changed();
                }
                UI::TextWrapped("In the game: drag the round handles to move the block and the square ones "
                    + "to size it. Click a block's name to pick it. 'At camera' puts it "
                    + "30 m in front of where the camera looks. A block turns yellow while your car "
                    + "touches it, which is when training ends the race.");
            }
        }
    }
    UI::End();
}

// ---------------------------------------------------------------- keeping the file in step

void Main()
{
    while (true) {
        string uid = CurrentMapUid();
        if (uid != g_MapUid) {
            if (g_Dirty) SaveBlocks();
            g_MapUid = uid;
            LoadBlocks();
            g_Note = "";
        }
        if (g_MapUid != "") {
            if (g_Dirty && g_Drag < 0 && Time::Now - g_DirtySince > 400) {
                SaveBlocks();
            } else if (!g_Dirty && g_Drag < 0 && Time::Now >= g_NextFileCheck) {
                // The control panel may have changed the blocks: show what the file holds.
                g_NextFileCheck = Time::Now + 2000;
                if (ReadFileText(MapFile()) != g_FileText) {
                    int kept = g_Selected;
                    LoadBlocks();
                    if (kept >= 0 && kept < int(g_Blocks.Length)) g_Selected = kept;
                }
            }
        }
        sleep(100);
    }
}
