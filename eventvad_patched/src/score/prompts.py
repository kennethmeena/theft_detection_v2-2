"""
RECONSTRUCTED PROMPTS - the public EventVAD release ships the placeholder
string "prompt" instead of its hierarchical prompts. These follow the
paper's description (describe the event first, then judge it and output a
score) and are OUR reconstruction. Report them verbatim in the appendix and
label results as a re-implementation. Edit here if you obtain the originals.
"""

DESCRIBE_PROMPT = (
    "Describe what happens in this surveillance video clip. Focus on the people, "
    "their actions and interactions, any objects they pick up, carry or handle, "
    "and any vehicles. Be factual and concise."
)

SCORE_PROMPT = (
    "You are an expert in surveillance video anomaly detection.\n"
    "Description of the clip: {description}\n\n"
    "Anomalous events are crimes or dangerous incidents such as abuse, arrest, arson, "
    "assault, burglary, explosion, fighting, road accidents, robbery, shooting, "
    "shoplifting, stealing and vandalism. Normal events are ordinary everyday activities.\n"
    "Watch the clip and rate how likely it is that it contains an anomalous event, on a "
    "scale from 0 to 1, where 0 means certainly normal and 1 means certainly anomalous. "
    "Answer with a single number only."
)

# Single-step variant (ablation / fallback): no description step.
SINGLE_PROMPT = SCORE_PROMPT.replace("Description of the clip: {description}\n\n", "")
