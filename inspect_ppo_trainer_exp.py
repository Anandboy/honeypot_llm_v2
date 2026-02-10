from trl.experimental.ppo import PPOTrainer
import inspect
import trl

print(f"TRL Version: {trl.__version__}")
print("Experimental PPOTrainer Init args:")
try:
    print(inspect.signature(PPOTrainer.__init__))
except ValueError:
    print("Could not get signature")
