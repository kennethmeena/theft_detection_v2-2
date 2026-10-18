"""
Rule weights (prior anomaly scores) shared by BOTH reasoning backends.

Every event a rule emits carries `score = RULE_WEIGHTS[type]`, except
'pickpocket', whose score comes from the multi-factor formula in
SceneGraphGenerator.detect_pickpocket(). Because Prolog and the Python
fallback read the same table, ablation A1 (Prolog vs Python) compares the
reasoning backends only, not two different scoring schemes.

These are hand-set priors, chosen BEFORE looking at any UCF-Crime test data.
`experiments/calibrate.py` can replace them with weights fitted on a
development split of the UCF-Crime *training* videos (ablation A2).
"""

# event type -> prior score in [0, 1]
RULE_WEIGHTS = {
    'contact_theft':         0.90,  # person touching a previously-static object that starts moving
    'multiple_theft':        0.90,  # person near >= 2 previously-static valuables that are moving
    'theft':                 0.85,  # person near a previously-static object that starts moving
    'car_theft':             0.85,  # person near a previously-parked car that starts moving
    'theft_disappearance':   0.80,  # static object vanishes (not at the frame border) after a person was near
    'theft_teleport':        0.75,  # static object vanishes and the same class reappears far away
    'theft_movement':        0.70,  # static object displaced from its origin after a person was near
    'car_break_in':          0.40,  # person in contact with a parked car (weak; common in normal footage)
    'suspicious_proximity':  0.20,  # person near a portable valuable (weak graded prior)
    # 'pickpocket' is scored by its own formula (0.30 .. 0.99)
}

# Prolog predicate -> event type
PREDICATE_TO_TYPE = {
    'theft': 'theft',
    'contact_theft': 'contact_theft',
    'theft_by_movement': 'theft_movement',
    'theft_by_disappearance': 'theft_disappearance',
    'theft_by_teleport': 'theft_teleport',
    'car_theft': 'car_theft',
    'car_break_in': 'car_break_in',
    'multiple_objects_stolen': 'multiple_theft',
    'suspicious_proximity': 'suspicious_proximity',
}

ALL_EVENT_TYPES = sorted(list(RULE_WEIGHTS.keys()) + ['pickpocket'])

# Minimum score for an event to raise a visible alert in the GUI / web app.
# (Experiments use every event; this only affects the live display.)
ALERT_THRESHOLD = 0.5
