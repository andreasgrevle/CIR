# Movement features and engagement score for one tracked person.
# Field order mirrors greet_bot.core.features.FEATURE_NAMES.
int32 track_id
float32 distance
float32 approach_speed
float32 lateral_speed
float32 speed
float32 deceleration
float32 facing
float32 facing_frac
float32 time_tracked
float32 time_in_zone
float32 bearing
float32 score          # P(wants to be greeted)
