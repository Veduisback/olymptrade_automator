import os
import torch

from dqn_model import DQN


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "dqn_counter_agent.pt")

ACTIONS = {
    0: "WAIT",
    1: "BUY",
    2: "SELL",
}


print("Loading model...")
print("Model path:", MODEL_PATH)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

print("Checkpoint loaded.")
print("Checkpoint keys:", checkpoint.keys())

state_dim = checkpoint["state_dim"]
feature_cols = checkpoint["feature_cols"]

print("State dimension:", state_dim)
print("Features:", feature_cols)

if len(feature_cols) != state_dim:
    print()
    print("WARNING:")
    print(
        f"state_dim = {state_dim}, "
        f"but feature_cols contains {len(feature_cols)} features."
    )
    print(
        "We will NOT invent the missing features."
    )

# ---------------------------------------------------------
# CREATE MODEL
# ---------------------------------------------------------

model = DQN(
    input_size=state_dim,
    output_size=3
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print()
print("Model loaded successfully.")
print("Agent is ready.")

# ---------------------------------------------------------
# TEST
# ---------------------------------------------------------

print()
print("=" * 50)
print("TESTING DQN AGENT")
print("=" * 50)

# TEMPORARY TEST ONLY.
# This is NOT a real market state.
test_state = torch.zeros(
    (1, state_dim),
    dtype=torch.float32
)

with torch.no_grad():
    q_values = model(test_state)

q_values = q_values[0].numpy()

print()
print("Q-values:")
print(q_values)

action = int(q_values.argmax())

print()
print("Selected action:")
print(action, "-", ACTIONS[action])

print()
print("TEST COMPLETE")