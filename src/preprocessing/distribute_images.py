import os
import shutil
import argparse

def distribute_images(source_folder, max_images_per_folder=20):
    # Ensure the source folder exists
    if not os.path.exists(source_folder):
        print("Source folder does not exist.")
        return
    
    # Get a list of all files in the source folder
    images = [f for f in os.listdir(source_folder) if os.path.isfile(os.path.join(source_folder, f))]
    
    # Calculate the number of folders needed
    total_images = len(images)
    total_folders = (total_images + max_images_per_folder - 1) // max_images_per_folder
    
    # Create and populate folders
    for folder_index in range(total_folders):
        # Create a new folder
        new_folder_path = os.path.join(source_folder, f'Folder_{folder_index+1}')
        os.makedirs(new_folder_path, exist_ok=True)
        
        # Move images to the new folder
        start_index = folder_index * max_images_per_folder
        end_index = min(start_index + max_images_per_folder, total_images)
        
        for image in images[start_index:end_index]:
            shutil.move(os.path.join(source_folder, image), new_folder_path)
            
        print(f'Moved {end_index - start_index} images to {new_folder_path}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Distribute images into folders with a maximum of 20 images per folder.')
    parser.add_argument('source_folder', type=str, help='Path to the source folder containing the images')
    
    args = parser.parse_args()
    
    distribute_images(args.source_folder)
