# Code to upload a local model directory to Hugging Face Hub

from huggingface_hub import HfApi, upload_file

# Replace with your info
REPO_ID = "rcsatyaki/Swin-BathyUnet"
LOCAL_PATH = '/home/chowdhury.207/From_Bands_to_Depth/model_final'
REMOTE_PATH = "model_final"  # how it will be named in the HF repo

api = HfApi()

upload_file(
    path_or_fileobj=LOCAL_PATH,
    path_in_repo=REMOTE_PATH,
    repo_id=REPO_ID,
    repo_type="model",
)
print("Upload complete.")
