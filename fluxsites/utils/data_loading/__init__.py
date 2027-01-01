import os

# Set HDF5 environment variable to avoid file-locking issues.
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
