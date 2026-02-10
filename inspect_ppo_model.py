from trl import AutoModelForCausalLMWithValueHead
import inspect

print("AutoModelForCausalLMWithValueHead Init args:")
try:
    print(inspect.signature(AutoModelForCausalLMWithValueHead.__init__))
except ValueError:
    print("Could not get signature")
