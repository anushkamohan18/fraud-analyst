"""Payment fraud detection and investigation."""

# Must load before faiss. Each bundles its own OpenMP on macOS, and importing faiss first makes
# LightGBM's worker threads crash with a segmentation fault.
import lightgbm  # noqa: F401
