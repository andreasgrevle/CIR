# A greeting decision. executed=false is a shadow decision (baseline phase).
std_msgs/Header header
int32 track_id
string policy         # baseline | everyone | predictive
bool executed
string trigger        # zone | score
float32 score
float32 distance
float32 bearing
