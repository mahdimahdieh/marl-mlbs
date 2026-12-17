import os
from glob import glob

# List available models
print("Available models in ./models/:")
models = glob("./models/*.zip")
for model in models:
    size = os.path.getsize(model) // 1024  # Size in KB
    mtime = os.path.getmtime(model)
    from datetime import datetime

    mod_time = datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M:%S')
    print(f"  {model} ({size} KB, {mod_time})")

# Test with the latest model
if models:
    latest_model = max(models, key=os.path.getmtime)
    print(f"\nTesting with latest model: {latest_model}")

    # Import and run test
    from main_training import test_model

    test_model(model_path=latest_model, num_episodes=3)
else:
    print("No models found. Run training first.")