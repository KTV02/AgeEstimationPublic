import os

def rename_files_in_order(folder_path, prefix="file", extension=None):
    # List only files (not directories)
    files = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]

    # Sort the files alphabetically 
    files.sort()

    # Rename each file
    for i, filename in enumerate(files, start=1):
        # Get file extension (unless explicitly specified)
        ext = extension or os.path.splitext(filename)[1]
        new_name = f"{i:03d}{ext}"
        
        src = os.path.join(folder_path, filename)
        dst = os.path.join(folder_path, new_name)

        print(f"Renaming: {filename} -> {new_name}")
        os.rename(src, dst)

target_folder = "old_testdata/semantic_segmentation/P001/"
rename_files_in_order(target_folder)
