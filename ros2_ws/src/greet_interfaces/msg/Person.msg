# One person seen by the camera in one frame. No image data, no identity.
int32 track_id        # tracker ID, only stable while the person stays in view
float32 distance      # m, estimated from torso length (monocular)
float32 bearing       # rad, positive = right side of the image
float32 x             # m, forward from the camera
float32 y             # m, lateral, positive = right side of the image
float32 facing        # 0..1, 1 = face and body toward the camera
float32 confidence    # detector confidence
bool reliable         # false if no size reference was visible
float32[4] bbox       # normalised x1, y1, x2, y2 (for the debug overlay)
