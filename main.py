import tkinter as tk
from tkinter import filedialog
import tifffile as tiff
import numpy as np
from PIL import Image, ImageTk

class Masker3D:
    def __init__(self, root):
        self.root = root
        self.root.title("3D Bitmask Tool")
        
        self.stack = None
        self.mask = None
        self.z_index = 0

        self.btn_load = tk.Button(root, text="Load 3D .tif file", command=self.load_file)
        self.btn_load.pack()

        self.canvas = tk.Canvas(root, width=600, height=500)
        self.canvas.pack()

        self.slider = tk.Scale(root, from_=0, to=100, orient="horizontal", command=self.update_slice)
        self.slider.pack(fill="x")

        self.btn_mask = tk.Button(root, text="Apply Threshold Mask", command=self.apply_segmentation_mask)
        self.btn_mask.pack()

    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("tiff files", "*.tif *.tiff")])
        if file_path:
            # load as (Z, Y, X)
            self.stack = tiff.imread(file_path)
            self.mask = np.zeros_like(self.stack, dtype=np.uint8)
            
            self.slider.config(to=len(self.stack) - 1)
            self.show_slice()

    def apply_segmentation_mask(self):
        # TODO: Use cellpose image segmentation model to create bitmask and display it
        # Currently just shows all nonzero values as part of the mask when pressed
        self.mask = self.stack
        self.show_slice()
        pass

    def show_slice(self):
        if self.stack is None: return
        
        # get current slice
        img_slice = self.stack[self.z_index]
        mask_slice = self.mask[self.z_index]

        # normalization from 0-255 for display
        img_display = ((img_slice - img_slice.min()) / (img_slice.max() - img_slice.min()) * 255).astype(np.uint8)
        
        # merge Mask (will use red as overlay)
        img_rgb = Image.fromarray(img_display).convert("RGB")
        mask_overlay = Image.fromarray(mask_slice).convert("L")
        
        # create red tint where the mask is active
        red_mask = Image.new("RGB", img_rgb.size, (255, 0, 0))
        img_final = Image.composite(red_mask, img_rgb, mask_overlay)

        self.tk_img = ImageTk.PhotoImage(image=img_final)
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)
        print(f'Show Slice z: {self.z_index}')

    def update_slice(self, val):
        self.z_index = int(val)
        self.show_slice()

if __name__ == "__main__":
    root = tk.Tk()
    app = Masker3D(root)
    root.mainloop()