"""Download the pinned base model into the Hugging Face cache (HF_HOME), anonymously."""

from huggingface_hub import snapshot_download

from boreas_cosmos_diffusion.train_loop import MODEL_REPO, MODEL_REVISION

print(snapshot_download(MODEL_REPO, revision=MODEL_REVISION))
