import os
from torch.utils.data import Dataset
from PIL import Image

class UnlabeledDataset(Dataset):
    def __init__(self, root_dir, transform_weak, transform_strong):
        self.root_dir = root_dir
        self.transform_weak = transform_weak
        self.transform_strong = transform_strong

        self.image_paths = []
        for dp, dn, filenames in os.walk(root_dir):
            for f in filenames:
                if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(dp, f))
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        img_weak = self.transform_weak(image)
        img_strong = self.transform_strong(image)
        return img_weak, img_strong