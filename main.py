import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
import tifffile as tiff
import numpy as np
from PIL import Image, ImageTk
import matplotlib.cm as cm
import os
from hologram_generator import generate_phase_mask_from_bitmask
from reconstruct_phase_mask import reconstruct
from settings_dialog import SettingsDialog, DEFAULT_PARAMS
from coordinate_transform import compute_slm_normal
import llsm_processor

class Masker3D:
    def __init__(self, root):
        self.root = root
        self.root.title("3D Bitmask Tool")
        
        self.stack = None
        self.mask = None
        self.imported_mask = None
        self.z_index = 0
        self.show_mask = True
        self.phase_mask = None
        
        # offsets for panning
        self.offset_x = 0
        self.offset_y = 0
        self.pan_start_x = 0
        self.pan_start_y = 0

        # LLSM processing state
        self.raw_data_path = None
        self.psf_path = None
        self.otf_path = None
        self.processing_params = dict(DEFAULT_PARAMS)



        # create main layout
        self.left_frame = tk.Frame(root)
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        # make left panel scrollable for all the buttons
        self.left_canvas = tk.Canvas(self.left_frame, width=200)
        self.left_scrollbar = tk.Scrollbar(self.left_frame, orient="vertical", command=self.left_canvas.yview)
        self.left_inner = tk.Frame(self.left_canvas)
        self.left_inner.bind("<Configure>", lambda e: self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all")))
        self.left_canvas.create_window((0, 0), window=self.left_inner, anchor="nw")
        self.left_canvas.configure(yscrollcommand=self.left_scrollbar.set)
        self.left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.left_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.editor_frame = tk.Frame(root)
        self.editor_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.phase_mask_frame = tk.Frame(root, bd=2, relief=tk.SUNKEN)
        self.phase_mask_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # ── LLSM Processing Section ──
        llsm_frame = tk.LabelFrame(self.left_inner, text="LLSM Processing", padx=5, pady=5)
        llsm_frame.pack(pady=5, fill=tk.X)

        self.btn_load_raw = tk.Button(llsm_frame, text="Load Raw LLSM Data", command=self.load_raw_llsm)
        self.btn_load_raw.pack(pady=2, fill=tk.X)

        self.btn_load_psf = tk.Button(llsm_frame, text="Load PSF", command=self.load_psf)
        self.btn_load_psf.pack(pady=2, fill=tk.X)

        self.btn_settings = tk.Button(llsm_frame, text="Processing Settings", command=self.open_settings)
        self.btn_settings.pack(pady=2, fill=tk.X)

        self.btn_process = tk.Button(llsm_frame, text="Process Raw Image", command=self.process_raw_image)
        self.btn_process.pack(pady=2, fill=tk.X)

        self.btn_deskew = tk.Button(llsm_frame, text="Deskew Only", command=self.deskew_only)
        self.btn_deskew.pack(pady=2, fill=tk.X)

        self.llsm_status_label = tk.Label(llsm_frame, text="No data loaded", fg="gray", wraplength=180, justify="left")
        self.llsm_status_label.pack(pady=2, fill=tk.X)

        # ── Image / Mask Section ──
        mask_frame = tk.LabelFrame(self.left_inner, text="Image & Mask", padx=5, pady=5)
        mask_frame.pack(pady=5, fill=tk.X)

        self.btn_load = tk.Button(mask_frame, text="Load 3D .tif file", command=self.load_file)
        self.btn_load.pack(pady=2, fill=tk.X)

        self.btn_specify = tk.Button(mask_frame, text="Specify Constraints", command=self.specify_constraints)
        self.btn_specify.pack(pady=2, fill=tk.X)

        # create editor widgets
        self.canvas = tk.Canvas(self.editor_frame, width=600, height=500)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # bind mouse event for painting
        self.brush_size = 0  # Brush radius in pixels (0 for single 1x1 voxel)
        self.canvas.bind("<Button-1>", lambda e: self.paint(e, erase=False))
        self.canvas.bind("<B1-Motion>", lambda e: self.paint(e, erase=False))

        # bind mouse event for erasing
        self.canvas.bind("<Button-3>", lambda e: self.paint(e, erase=True))
        self.canvas.bind("<B3-Motion>", lambda e: self.paint(e, erase=True))

        # bind mouse wheel event for zoom (requires Ctrl/Cmd to distinguish from pan)
        self.zoom_factor = 1.0
        self.canvas.bind("<Control-MouseWheel>", self.zoom)
        self.canvas.bind("<Command-MouseWheel>", self.zoom)
        self.canvas.bind("<Control-Button-4>", self.zoom)
        self.canvas.bind("<Control-Button-5>", self.zoom)

        # bind scroll events for panning (trackpad swipe)
        self.canvas.bind("<MouseWheel>", self.pan_scroll_y)
        self.canvas.bind("<Button-4>", self.pan_scroll_y)
        self.canvas.bind("<Button-5>", self.pan_scroll_y)
        
        self.canvas.bind("<Shift-MouseWheel>", self.pan_scroll_x)
        self.canvas.bind("<Shift-Button-4>", self.pan_scroll_x)
        self.canvas.bind("<Shift-Button-5>", self.pan_scroll_x)

        # bind middle click for panning
        self.canvas.bind("<Button-2>", self.start_pan)
        self.canvas.bind("<B2-Motion>", self.pan)

        self.slider = tk.Scale(self.editor_frame, from_=0, to=100, orient="horizontal", command=self.update_slice)
        self.slider.pack(fill="x")

        # create phase mask frame
        tk.Label(self.phase_mask_frame, text="Generated Phase Mask").pack(pady=5)
        self.phase_mask_canvas = tk.Canvas(self.phase_mask_frame, width=600, height=500)
        self.phase_mask_canvas.pack(fill=tk.BOTH, expand=True)
        self.phase_mask_canvas.bind("<Configure>", self.on_phase_mask_canvas_resize)

        self.btn_mask = tk.Button(mask_frame, text="Apply Bit Mask", command=self.apply_segmentation_mask)
        self.btn_mask.pack(pady=2, fill=tk.X)

        self.btn_rm_mask = tk.Button(mask_frame, text="View without Bit Mask", command=self.view_original)
        self.btn_rm_mask.pack(pady=2, fill=tk.X)

        self.btn_delete_mask = tk.Button(mask_frame, text="Delete Bit Mask", command=self.delete_mask)
        self.btn_delete_mask.pack(pady=2, fill=tk.X)

        self.btn_import_mask = tk.Button(mask_frame, text="Import Bit Mask", command=self.import_mask)
        self.btn_import_mask.pack(pady=2, fill=tk.X)

        self.btn_export = tk.Button(mask_frame, text="Export Bit Mask", command=self.export_mask)
        self.btn_export.pack(pady=2, fill=tk.X)



        # ── Phase Mask Section ──
        phase_frame = tk.LabelFrame(self.left_inner, text="Phase Mask", padx=5, pady=5)
        phase_frame.pack(pady=5, fill=tk.X)

        self.btn_gen_phase_mask = tk.Button(phase_frame, text="Generate Phase Mask", command=self.generate_phase_mask)
        self.btn_gen_phase_mask.pack(pady=2, fill=tk.X)

        self.btn_export_phase_mask = tk.Button(phase_frame, text="Export Phase Mask", command=self.export_phase_mask)
        self.btn_export_phase_mask.pack(pady=2, fill=tk.X)

        self.btn_reconstruct = tk.Button(phase_frame, text="Reconstruct", command=self.reconstruct_hologram)
        self.btn_reconstruct.pack(pady=2, fill=tk.X)

    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("tiff files", "*.tif *.tiff")])
        if file_path:
            # load as (Z, Y, X)
            self.stack = tiff.imread(file_path)
            self.mask = np.zeros_like(self.stack, dtype=np.uint8)
            self.imported_mask = None
            self.show_mask = True
            
            self.slider.config(to=len(self.stack) - 1)
            self.show_slice()

    def specify_constraints(self):
        x = simpledialog.askinteger("Input", "Enter X dimension (width):", parent=self.root, minvalue=1)
        if x is None: return
        
        y = simpledialog.askinteger("Input", "Enter Y dimension (height):", parent=self.root, minvalue=1)
        if y is None: return
        
        z = simpledialog.askinteger("Input", "Enter Z dimension (number of slices):", parent=self.root, minvalue=1)
        if z is None: return

        self.stack = np.zeros((z, y, x), dtype=np.uint8)
        self.mask = np.zeros_like(self.stack, dtype=np.uint8)
        self.imported_mask = None
        self.show_mask = True
        self.z_index = 0
        self.slider.config(to=len(self.stack) - 1)
        self.slider.set(0)
        self.show_slice()

    def apply_segmentation_mask(self):
        # TODO: Use cellpose image segmentation model to create bitmask and display it
        # Currently just shows all nonzero values as part of the mask when pressed
        if self.stack is None:
            return
            
        self.show_mask = True
        if not np.any(self.mask):
            if self.imported_mask is not None:
                self.mask = self.imported_mask.copy()
            else:
                self.mask = (self.stack > 0).astype(np.uint8) * 255
        self.show_slice()

    def view_original(self):
        self.show_mask = False
        self.show_slice()

    def delete_mask(self):
        if self.mask is None:
            return
        self.mask.fill(0)
        self.imported_mask = None
        self.show_mask = True
        self.show_slice()

    def export_mask(self):
        if self.mask is None:
            return
        file_path = filedialog.asksaveasfilename(
            defaultextension=".tif",
            filetypes=[("TIFF files", "*.tif *.tiff"), ("All files", "*.*")],
            title="Save Mask As"
        )
        if file_path:
            tiff.imwrite(file_path, self.mask)
            print(f"Mask exported successfully to {file_path}")

    def import_mask(self):
        file_path = filedialog.askopenfilename(filetypes=[("tiff files", "*.tif *.tiff")])
        if file_path:
            imported_mask = tiff.imread(file_path)
            self.imported_mask = imported_mask.copy()
            self.show_mask = True
            if self.stack is None:
                self.stack = np.zeros_like(imported_mask, dtype=np.uint8)
                self.mask = imported_mask.copy()
                self.z_index = 0
                self.slider.config(to=len(self.stack) - 1)
                self.slider.set(0)
            else:
                if self.stack.shape != imported_mask.shape:
                    print(f"Warning: Imported mask shape {imported_mask.shape} does not match current image shape {self.stack.shape}.")
                self.mask = imported_mask.copy()
            self.show_slice()

    def generate_phase_mask(self):
        if self.mask is None or not np.any(self.mask):
            messagebox.showerror("Error", "Mask is empty. Please create or import a mask first.")
            return

        try:
            self.root.config(cursor="watch")
            self.root.update()

            # Compute the SLM beam normal from the configured SLM angle
            params = self.processing_params
            slm_normal = compute_slm_normal(params['slm_angle'])

            self.phase_mask = generate_phase_mask_from_bitmask(
                self.mask, maxiter=25, z_scale=1, slm_normal=slm_normal
            )

            self.root.config(cursor="")
            self.root.update()

            self.show_phase_mask(self.phase_mask)

        except Exception as e:
            self.root.config(cursor="")
            self.root.update()
            messagebox.showerror("Hologram Generation Error", f"An error occurred: {e}")
            print(f"Hologram generation failed: {e}")

    def export_phase_mask(self):
        if self.phase_mask is None:
            messagebox.showerror("Error", "No phase mask generated. Please generate one first.")
            return
            
        file_path = filedialog.asksaveasfilename(
            defaultextension=".tif",
            filetypes=[("TIFF files", "*.tif *.tiff"), ("NumPy files", "*.npy"), ("All files", "*.*")],
            title="Save Phase Mask As"
        )
        if file_path:
            if file_path.endswith('.npy'):
                np.save(file_path, self.phase_mask)
            else:
                tiff.imwrite(file_path, self.phase_mask)
            print(f"Phase mask exported successfully to {file_path}")
    
    def reconstruct_hologram(self):
        if self.phase_mask is None:
            messagebox.showerror("Error", "No phase mask generated. Please generate one first.")
            return

        try:
            self.root.config(cursor="watch")
            self.root.update()

            num_z_slices = len(self.stack) if self.stack is not None else 1
            recon_volume = reconstruct(self.phase_mask, num_z_slices=num_z_slices, z_scale=1)

            self.root.config(cursor="")
            self.root.update()

            self.show_reconstruction_window(recon_volume)
        except Exception as e:
            self.root.config(cursor="")
            self.root.update()
            messagebox.showerror("Reconstruction Error", f"An error occurred: {e}")
            print(f"Reconstruction failed: {e}")

    def show_reconstruction_window(self, recon_volume):
        top = tk.Toplevel(self.root)
        top.title("Reconstructed Hologram")
        top.geometry("600x600")

        recon_canvas = tk.Canvas(top)
        recon_canvas.pack(fill=tk.BOTH, expand=True)

        v_min, v_max = np.min(recon_volume), np.max(recon_volume)
        # store z-slice index to help with resize event redraw
        state = {'z': 0}

        def draw_image(event=None):
            z = state['z']
            recon_img = recon_volume[z]

            # use global normalization not per slice
            normalized_img = ((recon_img - v_min) / (v_max - v_min) if v_max > v_min else np.zeros_like(recon_img, dtype=float))
            
            colored_img = (cm.inferno(normalized_img) * 255).astype(np.uint8)
            img = Image.fromarray(colored_img)

            # get canvas dimensions
            canvas_width = recon_canvas.winfo_width()
            canvas_height = recon_canvas.winfo_height()

            # ensure canvas is actually rendered before attempting to resize
            if canvas_width > 1 and canvas_height > 1:
                img_aspect = img.width / img.height
                canvas_aspect = canvas_width / canvas_height
                
                if img_aspect > canvas_aspect:
                    # fit to width
                    new_width = canvas_width
                    new_height = int(new_width / img_aspect)
                else:
                    # fit to height
                    new_height = canvas_height
                    new_width = int(new_height * img_aspect)
                
                # require minimum size of 1x1.
                new_width = max(1, new_width)
                new_height = max(1, new_height)
                
                img = img.resize((new_width, new_height), Image.NEAREST)

            photo_img = ImageTk.PhotoImage(image=img)
            
            recon_canvas.delete("all")
            # center image in resized canvas
            recon_canvas.create_image(canvas_width/2, canvas_height/2, anchor="center", image=photo_img)
            recon_canvas.image = photo_img

        def update_recon_slice(val):
            state['z'] = int(val)
            draw_image()

        recon_canvas.bind("<Configure>", draw_image)
        slider = tk.Scale(top, from_=0, to=len(recon_volume)-1, orient="horizontal", command=update_recon_slice)
        slider.pack(fill="x", side=tk.BOTTOM)

        # calculate initial window sizes before the first draw
        update_recon_slice(0)

    def on_phase_mask_canvas_resize(self, event):
        if self.phase_mask is not None:
            self.show_phase_mask(self.phase_mask)

    def show_phase_mask(self, phase_mask):
        p_min, p_max = np.min(phase_mask), np.max(phase_mask)
        if p_max > p_min:
            normalized_mask = (phase_mask - p_min) / (p_max - p_min)
        else:
            normalized_mask = np.zeros_like(phase_mask, dtype=float)
        
        colored_mask = (cm.inferno(normalized_mask) * 255).astype(np.uint8)
        img = Image.fromarray(colored_mask)

        # resize image to fit canvas while maintaining aspect ratio
        canvas_width = self.phase_mask_canvas.winfo_width()
        canvas_height = self.phase_mask_canvas.winfo_height()

        if canvas_width > 1 and canvas_height > 1: # ensure canvas is rendered
            img_aspect = img.width / img.height
            canvas_aspect = canvas_width / canvas_height
            
            if img_aspect > canvas_aspect:
                # fit to width
                new_width = canvas_width
                new_height = int(new_width / img_aspect)
            else:
                # fit to height
                new_height = canvas_height
                new_width = int(new_height * img_aspect)
            
            resized_img = img.resize((new_width, new_height), Image.NEAREST)
            photo_img = ImageTk.PhotoImage(image=resized_img)
        else:
            photo_img = ImageTk.PhotoImage(image=img)

        self.phase_mask_canvas.delete("all")
        self.phase_mask_canvas.create_image(canvas_width/2, canvas_height/2, anchor="center", image=photo_img)
        self.phase_mask_canvas.image = photo_img # Keep a reference

    def show_slice(self):
        if self.stack is None: return
        
        # get current slice
        img_slice = self.stack[self.z_index]
        mask_slice = self.mask[self.z_index]

        # normalization from 0-255 for display
        img_min = img_slice.min()
        img_max = img_slice.max()
        if img_max > img_min:
            img_display = ((img_slice - img_min) / (img_max - img_min) * 255).astype(np.uint8)
        else:
            img_display = np.zeros_like(img_slice, dtype=np.uint8)
        
        # merge Mask (will use red as overlay)
        img_rgb = Image.fromarray(img_display).convert("RGB")
        
        if self.show_mask:
            mask_overlay = Image.fromarray(mask_slice).convert("L")
            # create red tint where the mask is active
            red_mask = Image.new("RGB", img_rgb.size, (255, 0, 0))
            img_final = Image.composite(red_mask, img_rgb, mask_overlay)
        else:
            img_final = img_rgb



        if self.zoom_factor != 1.0:
            new_size = (max(1, int(img_final.width * self.zoom_factor)), 
                        max(1, int(img_final.height * self.zoom_factor)))
            img_final = img_final.resize(new_size, Image.NEAREST)

        self.tk_img = ImageTk.PhotoImage(image=img_final)
        self.canvas.delete("all")
        self.canvas.create_image(self.offset_x, self.offset_y, anchor="nw", image=self.tk_img)
        print(f'Show Slice z: {self.z_index}')

    def update_slice(self, val):
        self.z_index = int(val)
        self.show_slice()

    def zoom(self, event):
        # respond to scroll wheel event
        if hasattr(event, 'delta') and event.delta != 0:
            if event.delta > 0:
                self.zoom_factor *= 1.1
            else:
                self.zoom_factor /= 1.1
        elif hasattr(event, 'num') and event.num in (4, 5):
            if event.num == 4:
                self.zoom_factor *= 1.1
            elif event.num == 5:
                self.zoom_factor /= 1.1
                
        # clamp zoom factor to prevent getting too small or too large
        self.zoom_factor = max(0.1, min(self.zoom_factor, 50.0))
        self.show_slice()

    def pan_scroll_y(self, event):
        if hasattr(event, 'delta') and event.delta != 0:
            delta = event.delta
            if abs(delta) >= 120:
                delta = (delta / 120) * 20
            self.offset_y += delta
        elif hasattr(event, 'num'):
            if event.num == 4:
                self.offset_y += 20
            elif event.num == 5:
                self.offset_y -= 20
        self.show_slice()

    def pan_scroll_x(self, event):
        if hasattr(event, 'delta') and event.delta != 0:
            delta = event.delta
            if abs(delta) >= 120:
                delta = (delta / 120) * 20
            self.offset_x += delta
        elif hasattr(event, 'num'):
            if event.num == 4:
                self.offset_x += 20
            elif event.num == 5:
                self.offset_x -= 20
        self.show_slice()

    def start_pan(self, event):
        self.pan_start_x = event.x
        self.pan_start_y = event.y

    def pan(self, event):
        dx = event.x - self.pan_start_x
        dy = event.y - self.pan_start_y
        self.offset_x += dx
        self.offset_y += dy
        self.pan_start_x = event.x
        self.pan_start_y = event.y
        self.show_slice()



    # ── LLSM Processing Methods ──

    def load_raw_llsm(self):
        """Load a raw LLSM TIFF stack."""
        file_path = filedialog.askopenfilename(
            filetypes=[("TIFF files", "*.tif *.tiff")],
            title="Select Raw LLSM Data"
        )
        if file_path:
            self.raw_data_path = file_path
            filename = os.path.basename(file_path)
            self.llsm_status_label.config(text=f"Raw: {filename}", fg="blue")
            print(f"Loaded raw LLSM data: {file_path}")

    def load_psf(self):
        """Load a PSF TIFF file for deconvolution."""
        file_path = filedialog.askopenfilename(
            filetypes=[("TIFF files", "*.tif *.tiff")],
            title="Select PSF File"
        )
        if file_path:
            self.psf_path = file_path
            filename = os.path.basename(file_path)
            current = self.llsm_status_label.cget("text")
            self.llsm_status_label.config(text=f"{current}\nPSF: {filename}", fg="blue")
            print(f"Loaded PSF: {file_path}")

    def open_settings(self):
        """Open the processing settings dialog."""
        dialog = SettingsDialog(self.root, self.processing_params)
        self.root.wait_window(dialog)
        if dialog.result is not None:
            self.processing_params.update(dialog.result)
            print(f"Settings updated: {self.processing_params}")

    def process_raw_image(self):
        """Run deskew + deconvolution on loaded raw LLSM data."""
        if self.raw_data_path is None:
            messagebox.showerror("Error", "No raw LLSM data loaded. Use 'Load Raw LLSM Data' first.")
            return

        if self.psf_path is None:
            messagebox.showerror("Error", "No PSF file loaded. Use 'Load PSF' first.")
            return

        if not llsm_processor.is_available():
            messagebox.showerror("Error",
                f"pycudadecon is not available:\n{llsm_processor.get_import_error()}\n\n"
                "Install with: conda install -c conda-forge pycudadecon")
            return

        try:
            self.root.config(cursor="watch")
            self.root.update()
            self.llsm_status_label.config(text="Generating OTF...", fg="orange")
            self.root.update()

            # Generate OTF from PSF
            params = self.processing_params
            self.otf_path = llsm_processor.make_otf_from_psf(
                self.psf_path,
                dz_psf=params['dz_psf'],
                dx_psf=params['dx_psf']
            )

            self.llsm_status_label.config(text="Processing (deskew + decon)...", fg="orange")
            self.root.update()

            # Run deskew + deconvolution
            result = llsm_processor.process_raw_llsm(
                self.raw_data_path,
                self.otf_path,
                dz_data=params['dz_data'],
                dx_data=params['dx_data'],
                deskew_angle=params['deskew_angle'],
                n_iters=params['n_iters']
            )

            # Load the processed result as the active stack
            self.stack = result
            self.mask = np.zeros_like(self.stack, dtype=np.uint8)
            self.imported_mask = None
            self.show_mask = True
            self.z_index = 0
            self.slider.config(to=len(self.stack) - 1)
            self.slider.set(0)
            self.show_slice()

            self.root.config(cursor="")
            self.llsm_status_label.config(
                text=f"Processed: {self.stack.shape[0]} slices\n"
                     f"Size: {self.stack.shape[2]}x{self.stack.shape[1]}",
                fg="green"
            )
            print(f"LLSM processing complete. Output shape: {self.stack.shape}")

        except Exception as e:
            self.root.config(cursor="")
            self.root.update()
            self.llsm_status_label.config(text=f"Error: {e}", fg="red")
            messagebox.showerror("Processing Error", f"An error occurred:\n{e}")
            print(f"LLSM processing failed: {e}")

    def deskew_only(self):
        """Run deskew-only (no deconvolution) on loaded raw LLSM data."""
        if self.raw_data_path is None:
            messagebox.showerror("Error", "No raw LLSM data loaded. Use 'Load Raw LLSM Data' first.")
            return

        try:
            self.root.config(cursor="watch")
            self.root.update()
            self.llsm_status_label.config(text="Deskewing...", fg="orange")
            self.root.update()

            params = self.processing_params
            result = llsm_processor.deskew_only(
                self.raw_data_path,
                dz_data=params['dz_data'],
                dx_data=params['dx_data'],
                deskew_angle=params['deskew_angle']
            )

            # Load the deskewed result as the active stack
            self.stack = result
            self.mask = np.zeros_like(self.stack, dtype=np.uint8)
            self.imported_mask = None
            self.show_mask = True
            self.z_index = 0
            self.slider.config(to=len(self.stack) - 1)
            self.slider.set(0)
            self.show_slice()

            self.root.config(cursor="")
            self.llsm_status_label.config(
                text=f"Deskewed: {self.stack.shape[0]} slices\n"
                     f"Size: {self.stack.shape[2]}x{self.stack.shape[1]}",
                fg="green"
            )
            print(f"Deskew complete. Output shape: {self.stack.shape}")

        except Exception as e:
            self.root.config(cursor="")
            self.root.update()
            self.llsm_status_label.config(text=f"Error: {e}", fg="red")
            messagebox.showerror("Deskew Error", f"An error occurred:\n{e}")
            print(f"Deskew failed: {e}")



    # ── Paint Method ──

    def paint(self, event, erase=False):
        if self.stack is None or self.mask is None:
            return
            
        self.show_mask = True
            
        # get canvas coordinates and adjust for zoom and pan
        x = int((event.x - self.offset_x) / self.zoom_factor)
        y = int((event.y - self.offset_y) / self.zoom_factor)
        max_y, max_x = self.stack.shape[1], self.stack.shape[2]
        
        # calculate brush bounds, constrained to img dim
        y_min, y_max = max(0, y - self.brush_size), min(max_y, y + self.brush_size + 1)
        x_min, x_max = max(0, x - self.brush_size), min(max_x, x + self.brush_size + 1)
        
        if y_min < max_y and x_min < max_x and y_max > 0 and x_max > 0:
            self.mask[self.z_index, y_min:y_max, x_min:x_max] = 0 if erase else 255
            self.show_slice()

if __name__ == "__main__":
    root = tk.Tk()
    app = Masker3D(root)
    root.mainloop()