import cv2 as cv
import numpy as np
from tkinter import *
from collections import deque

class BaseFilter:
    def __init__(self):
        self.config = {}
        self.config_frame = None
        self.update_callback = None
        self.visible = True
        self.info = {}

    def configure(self):
        raise NotImplementedError

    def apply(self, image):
        return self.apply_filter(image), self.info
    
    def apply_filter(self, image):
        return image

    def serialize_config(self):
        # Convert NumPy types to native Python types for JSON serialization
        config_serializable = {}
        for key, value in self.config.items():
            if isinstance(value, np.ndarray):
                # Convert numpy arrays to lists
                config_serializable[key] = value.tolist()
            elif isinstance(value, (np.int_, np.intc, np.intp, np.int8, np.int16, np.int32, np.int64,
                                    np.uint8, np.uint16, np.uint32, np.uint64)):
                # Convert numpy integers to Python int
                config_serializable[key] = int(value)
            elif isinstance(value, (np.float16, np.float32, np.float64)):
                # Convert numpy floats to Python float
                config_serializable[key] = float(value)
            else:
                # Assume the value is already serializable
                config_serializable[key] = value

        return {
            "type": self.__class__.__name__,
            "config": config_serializable
        }

    @staticmethod
    def deserialize_config(config):
        return config
    
    def visualise(self, image):
        return image
    
    # UTILITIES

    def _is_binary(self, image):
        # Check if the image is binary AND grayscale
        if len(np.unique(image)) == 2 and len(image.shape) <= 2:
            return True
        return False
    
class ScreenshotFilter(BaseFilter):
    """Filter which is just a button that screenshots the current frame
    Useful for when ur finding a good HSV filter"""
    def __init__(self):
        super().__init__()
        self.screenshot = None

    def configure(self):
        Button(self.config_frame, text="Take Screenshot", command=self.take_screenshot).pack()

    def apply(self, image):
        if self.screenshot is None:
            self.screenshot = image
        
        return self.screenshot, {}
    
    def take_screenshot(self):
        self.screenshot = None

class HSVFilter(BaseFilter):
    def __init__(self):
        super().__init__()
        self.config = {'HSV_ranges': []}
        self.selected_filter_index = None

        # rapid_fire lets you create a new range with each click.
        # Usually, clicking modifies the range with index selected_filter_index,
        # and new ranges are created with a dedicated button.
        self.rapid_fire = False

    def configure(self):
        Button(self.config_frame, text="Rapid Fire", command=self._switch_rapid_fire).pack()

       # Listbox for displaying current filters
        self.filter_listbox = Listbox(self.config_frame)
        self.filter_listbox.pack()
        self.filter_listbox.bind('<<ListboxSelect>>', lambda e: self.on_filter_select(e)) 

        self._update_filter_listbox()

        Button(self.config_frame, text="Add Range", command = self.add_filter).pack()
        Button(self.config_frame, text="Delete Range", command = self.delete_filter).pack()
        Button(self.config_frame, text="Configure", command = self.configure_range).pack()

    def _switch_rapid_fire(self):
        self.rapid_fire = not self.rapid_fire
        print(f'rapid_fire={self.rapid_fire}')

    def _update_filter_listbox(self):
        # Add existing filters to the listbox
        self.filter_listbox.delete(0, END)
        for i, _ in enumerate(self.config['HSV_ranges']):
            self.filter_listbox.insert(END, f"Filter {i}")

    def add_filter(self, center=[0, 0, 0]):
        new_filter_config = {'center': center, 'thresholds': [0, 0, 0]}
        self.config['HSV_ranges'].append(new_filter_config)
        self.filter_listbox.insert(END, f"Filter {len(self.config['HSV_ranges'])-1}")
        self.update_callback()

    def delete_filter(self):
        if self.selected_filter_index is None:
            return

        if 0 <= self.selected_filter_index < len(self.config['HSV_ranges']):
            del self.config['HSV_ranges'][self.selected_filter_index]

        self._update_filter_listbox()
        self.update_callback()

    def on_filter_select(self, event):
        selection = event.widget.curselection()
        if selection:
            self.selected_filter_index = selection[0]

    def configure_range(self):
        if self.selected_filter_index is None:
            return
        
        selected_filter = self.config['HSV_ranges'][self.selected_filter_index]

        # Create a new Toplevel window for the sliders
        slider_window = Toplevel()
        slider_window.title(f"Filter {self.selected_filter_index} Configuration")

        # Hue Entry
        Label(slider_window, text="Hue Value").pack()
        hue_var = StringVar()
        hue_var.set(selected_filter['center'][0])
        hue_var.trace_add("write", lambda *args: self.on_center_change(hue_var.get(), 0))
        hue_entry = Entry(slider_window, textvariable=hue_var)
        hue_entry.pack()

        # Saturation Entry
        Label(slider_window, text="Saturation Value").pack()
        sat_var = StringVar()
        sat_var.set(selected_filter['center'][1])
        sat_var.trace_add("write", lambda *args: self.on_center_change(sat_var.get(), 1))
        sat_entry = Entry(slider_window, textvariable=sat_var)
        sat_entry.pack()

        # Value Entry
        Label(slider_window, text="Value Value").pack()
        val_var = StringVar()
        val_var.set(selected_filter['center'][2])
        val_var.trace_add("write", lambda *args: self.on_center_change(val_var.get(), 2))
        val_entry = Entry(slider_window, textvariable=val_var)
        val_entry.pack()
        
        # Creating sliders for each HSV component within the config_frame
        Label(slider_window, text="Hue Threshold:").pack()
        hue_scale = Scale(slider_window, from_=0, to=89, orient=HORIZONTAL,
                          command=lambda val: self.on_threshold_change(val, 0))
        hue_scale.set(selected_filter['thresholds'][0])
        hue_scale.pack()

        Label(slider_window, text="Saturation Threshold:").pack()
        sat_scale = Scale(slider_window, from_=0, to=255, orient=HORIZONTAL,
                          command=lambda val: self.on_threshold_change(val, 1))
        sat_scale.set(selected_filter['thresholds'][1])
        sat_scale.pack()

        Label(slider_window, text="Value Threshold:").pack()
        val_scale = Scale(slider_window, from_=0, to=255, orient=HORIZONTAL,
                          command=lambda val: self.on_threshold_change(val, 2))
        val_scale.set(selected_filter['thresholds'][2])
        val_scale.pack()
        
    def on_mouse_click(self, event, x, y, flags, param, image, source=None):
        if self.selected_filter_index is None and not self.rapid_fire:
            return
        
        if event == cv.EVENT_LBUTTONDOWN and image is not None:
            bgr_color = image[y, x]
            bgr_color_image = np.uint8([[bgr_color]])
            hsv_color = cv.cvtColor(bgr_color_image, cv.COLOR_BGR2HSV)[0][0]
            hsv_color = hsv_color.tolist()

            if not self.rapid_fire:
                selected_range = self.config['HSV_ranges'][self.selected_filter_index]
                selected_range['center'] = hsv_color

            elif self.rapid_fire:
                self.add_filter(hsv_color)

    def on_threshold_change(self, val, h_s_v):
        if not self.config['HSV_ranges']:
            # If no range is defined, return
            return

        selected_range = self.config['HSV_ranges'][self.selected_filter_index]

        # Update the threshold based on whether h_s_v is 0 (hue), 1 (saturation), or 2 (value)
        selected_range['thresholds'][h_s_v] = int(val)

        self.update_callback()

    def on_center_change(self, val, h_s_v):
        # An Entry could contain a string; make sure it doesn't
        try:
            val = int(val)
        except ValueError:
            return

        if not self.config['HSV_ranges']:
            # If no range is defined, return
            return

        selected_range = self.config['HSV_ranges'][self.selected_filter_index]

        # Update the threshold based on whether h_s_v is 0 (hue), 1 (saturation), or 2 (value)
        selected_range['center'][h_s_v] = int(val)

        self.update_callback()

    def apply_filter(self, image):
        if not self.config['HSV_ranges']:
            return image

        final_mask = np.zeros(image.shape[:2], dtype=np.uint8)
        hsv_image = cv.cvtColor(image, cv.COLOR_BGR2HSV)

        for hsv_range in self.config['HSV_ranges']:
            center, thresholds = hsv_range['center'], hsv_range['thresholds']
            hsv_ranges = self.calc_hsv_ranges(center, thresholds)
            
            for range in hsv_ranges:
                lower_bound = np.array(range['HSV_min'], dtype=np.uint8)
                upper_bound = np.array(range['HSV_max'], dtype=np.uint8)
                current_mask = cv.inRange(hsv_image, lower_bound, upper_bound)
                final_mask = cv.bitwise_or(final_mask, current_mask)

        return cv.bitwise_and(image, image, mask=final_mask)
    
    def calc_hsv_ranges(self, center, thresholds):
        hue_min = (center[0] - thresholds[0]) % 180
        hue_max = (center[0] + thresholds[0]) % 180
        sat_min = max(center[1] - thresholds[1], 0)
        sat_max = min(center[1] + thresholds[1], 255)
        val_min = max(center[2] - thresholds[2], 0)
        val_max = min(center[2] + thresholds[2], 255)

        if hue_min > hue_max:
            return [
                {"HSV_min": [hue_min, sat_min, val_min], "HSV_max": [179, sat_max, val_max]},
                {"HSV_min": [0, sat_min, val_min], "HSV_max": [hue_max, sat_max, val_max]}
            ]
        else:
            return [
                {"HSV_min": [hue_min, sat_min, val_min], "HSV_max": [hue_max, sat_max, val_max]}
            ]

    def serialize_config(self):
        # for JSON serialization
        serializable_ranges = []
        for hsv_range in self.config['HSV_ranges']:
            serializable_range = {}
            for key, value in hsv_range.items():
                serializable_range[key] = [int(v) for v in value]
            serializable_ranges.append(serializable_range)

        return {
            "type": self.__class__.__name__,
            "config": {"HSV_ranges": serializable_ranges}
        }

class ContrastFilter(BaseFilter):
    """Add contrast to image"""
    def __init__(self):
        super().__init__()
        self.config = {'Contrast':1.0}

    def configure(self):
        # Creating a slider for the contrast level within the self.config_frame
        Label(self.config_frame, text="Contrast Level:").pack()
        contrast_scale = Scale(self.config_frame, from_=0.0, to=3.0, resolution=0.1, orient=HORIZONTAL,
                               command = self.on_contrast_change)
        contrast_scale.set(self.config['Contrast'])
        contrast_scale.pack()

    def on_contrast_change(self, val):
        self.config['Contrast'] = float(val)
        self.update_callback()

    def apply_filter(self, image):
        # Convert to float for more precision for transformations
        image_float = image.astype(np.float32)

        # Apply the contrast formula
        image_adjusted = image_float * self.config['Contrast']

        # Clip values to the valid range (0 to 255) and convert back to uint8
        image_adjusted = np.clip(image_adjusted, 0, 255).astype(np.uint8)

        return image_adjusted
    
class SaturationFilter(BaseFilter):
    """Add saturation to image"""
    def __init__(self):
        super().__init__()
        self.config = {'Saturation':1.0}

    def configure(self):
        # Creating a slider for the saturation level within the self.config_frame
        Label(self.config_frame, text="Saturation Level:").pack()
        sat_scale = Scale(self.config_frame, from_=0.0, to=3.0, resolution=0.1, orient=HORIZONTAL,
                          command = self.on_saturation_change)
        sat_scale.set(self.config['Saturation'])
        sat_scale.pack()

    def on_saturation_change(self, val):
        self.config['Saturation'] = float(val)
        self.update_callback()

    def apply_filter(self, image):
        if self.config['Saturation'] == 1.0:
            return image

        # Convert to HSV, adjust saturation, and convert back to BGR
        hsv_image = cv.cvtColor(image, cv.COLOR_BGR2HSV).astype("float32")
        hsv_image[..., 1] *= self.config['Saturation']
        hsv_image[..., 1] = np.clip(hsv_image[..., 1], 0, 255)
        adjusted_image = cv.cvtColor(hsv_image.astype("uint8"), cv.COLOR_HSV2BGR)
        return adjusted_image

class DilationFilter(BaseFilter):
    def __init__(self):
        super().__init__()
        self.config = {'dilation_size': 1}

    def configure(self):
        Label(self.config_frame, text="Dilation Size:").pack()
        dilation_size_scale = Scale(self.config_frame, from_=1, to=10, orient=HORIZONTAL,
                                    command=self.on_dilation_size_change)
        dilation_size_scale.set(self.config['dilation_size'])  # Set to current value in config
        dilation_size_scale.pack()

    def on_dilation_size_change(self, val):
        self.config['dilation_size'] = int(val)
        self.update_callback()

    def apply_filter(self, image):
        kernel_size = self.config['dilation_size']
        kernel = cv.getStructuringElement(cv.MORPH_RECT, (kernel_size, kernel_size))
        return cv.dilate(image, kernel)
    
class ErosionFilter(BaseFilter):
    def __init__(self):
        super().__init__()
        self.config = {'erosion_size': 1}

    def configure(self):
        Label(self.config_frame, text="Erosion Size:").pack()
        erosion_size_scale = Scale(self.config_frame, from_=1, to=10, orient=HORIZONTAL,
                                   command=self.on_erosion_size_change)
        erosion_size_scale.set(self.config['erosion_size'])  # Set to current value in config
        erosion_size_scale.pack()

    def on_erosion_size_change(self, val):
        self.config['erosion_size'] = int(val)
        self.update_callback()

    def apply_filter(self, image):
        kernel_size = self.config['erosion_size']
        kernel = cv.getStructuringElement(cv.MORPH_RECT, (kernel_size, kernel_size))
        return cv.erode(image, kernel)

class ThresholdFilter(BaseFilter):
    """Apply binary thresholding to the image"""
    """i.e. convert to grayscale and set pixels above threshold to 255 and below threshold to 0"""
    def __init__(self):
        super().__init__()
        self.config = {'threshold_value': 127, 'max_value': 255}

    def configure(self):
        Label(self.config_frame, text="Threshold Value:").pack()
        threshold_scale = Scale(self.config_frame, from_=0, to=255, orient=HORIZONTAL,
                                command=self.on_threshold_value_change)
        threshold_scale.set(self.config['threshold_value'])
        threshold_scale.pack()

        Label(self.config_frame, text="Max Value:").pack()
        max_value_scale = Scale(self.config_frame, from_=0, to=255, orient=HORIZONTAL,
                                command=self.on_max_value_change)
        max_value_scale.set(self.config['max_value'])
        max_value_scale.pack()

    def on_threshold_value_change(self, val):
        self.config['threshold_value'] = int(val)
        self.update_callback()

    def on_max_value_change(self, val):
        self.config['max_value'] = int(val)
        self.update_callback()

    def apply_filter(self, image):
        # Convert the image to grayscale if it's not already
        if len(image.shape) == 3:
            image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        # Apply binary thresholding to the grayscale image
        threshold_value = self.config['threshold_value']
        max_value = self.config['max_value']
        _, binary_image = cv.threshold(image, threshold_value, max_value, cv.THRESH_BINARY)
        return binary_image
    
class RangeFilter(BaseFilter):
    """Define a range in which pixels are set to 255. Pixels outside the range are set to 0."""
    """Returns a binary image."""
    def __init__(self):
        super().__init__()
        self.config = {'lower_bound': 127, 'upper_bound': 255}

    def configure(self):
        Label(self.config_frame, text="Lower Bound:").pack()
        lower_bound_scale = Scale(self.config_frame, from_=0, to=255, orient=HORIZONTAL,
                                  command=self.on_lower_bound_change)
        lower_bound_scale.set(self.config['lower_bound'])
        lower_bound_scale.pack()

        Label(self.config_frame, text="Upper Bound:").pack()
        upper_bound_scale = Scale(self.config_frame, from_=0, to=255, orient=HORIZONTAL,
                                  command=self.on_upper_bound_change)
        upper_bound_scale.set(self.config['upper_bound'])
        upper_bound_scale.pack()

    def on_lower_bound_change(self, val):
        self.config['lower_bound'] = int(val)
        self.update_callback()

    def on_upper_bound_change(self, val):
        self.config['upper_bound'] = int(val)
        self.update_callback()

    def apply_filter(self, image):
        # Convert the image to grayscale if it's not already
        if len(image.shape) == 3:
            image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        # Apply range thresholding to the grayscale image
        lower_bound = self.config['lower_bound'] # e.g. 127
        upper_bound = self.config['upper_bound'] # e.g. 255
        binary_image = cv.inRange(image, lower_bound, upper_bound)
        return binary_image

class MinimumPixelCountFilter(BaseFilter):
    """Useless"""
    def __init__(self):
        super().__init__()
        # Initialize configuration with default values
        self.config = {
            'brightness_threshold': 0,
            'pixel_count_threshold': 1000
        }

    def configure(self):
        # Create sliders for brightness and pixel count thresholds
        Label(self.config_frame, text="Brightness Threshold:").pack()
        brightness_scale = Scale(self.config_frame, from_=0, to=255, orient=HORIZONTAL,
                                 command=self.on_brightness_threshold_change)
        brightness_scale.set(self.config['brightness_threshold'])
        brightness_scale.pack()

        Label(self.config_frame, text="Minimum Pixel Count:").pack()
        pixel_count_scale = Scale(self.config_frame, from_=0, to=10000, orient=HORIZONTAL,
                                  command=self.on_pixel_count_threshold_change)
        pixel_count_scale.set(self.config['pixel_count_threshold'])
        pixel_count_scale.pack()

    def on_brightness_threshold_change(self, val):
        self.config['brightness_threshold'] = int(val)
        self.update_callback()

    def on_pixel_count_threshold_change(self, val):
        self.config['pixel_count_threshold'] = int(val)
        self.update_callback()

    def apply_filter(self, image, min_threshold=True):
        if len(image.shape) == 2:
            grayscale = image
        else:
            # Convert the image to grayscale
            grayscale = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        # Count pixels above the brightness threshold
        count = cv.countNonZero(cv.threshold(grayscale, self.config['brightness_threshold'], 255, cv.THRESH_BINARY)[1])

        # Return original image if count exceeds the pixel count threshold, else return black image
        if min_threshold:
            if count >= self.config['pixel_count_threshold']:
                return image
        else:
            if count <= self.config['pixel_count_threshold']:
                return image
        return np.zeros(image.shape, dtype=image.dtype)

class MaxPixelCountFilter(MinimumPixelCountFilter):
    def __init__(self):
        super().__init__()

    def apply_filter(self, image):
        super().apply(image, min_threshold=False)

class GrayscaleFilter(BaseFilter):
    def __init__(self):
        super().__init__()
        self.config = {}

    def configure(self):
        pass

    def apply_filter(self, image):
        return cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    
class CropFilter(BaseFilter):
    def __init__(self):
        super().__init__()
        self.config = {'crops': []}
        self.selected_crop_index = None
        self.temporary_crop_start = None

    def configure(self, mode='Crop'):
        self.crop_listbox = Listbox(self.config_frame)
        self.crop_listbox.pack()
        self.crop_listbox.bind('<<ListboxSelect>>', lambda e: self.on_crop_select(e))
        self._update_crop_listbox()

        Button(self.config_frame, text=f"Add {mode}", command=self.add_crop).pack()
        Button(self.config_frame, text=f"Delete {mode}", command=self.delete_crop).pack()

    def _update_crop_listbox(self):
        self.crop_listbox.delete(0, END)
        for i, _ in enumerate(self.config['crops']):
            self.crop_listbox.insert(END, f"Crop {i}")

    def add_crop(self):
        new_crop_config = {'top_left': [0, 0], 'bottom_right': [100, 100]}
        self.config['crops'].append(new_crop_config)
        self._update_crop_listbox()
        self.update_callback()

    def delete_crop(self):
        if self.selected_crop_index is None:
            return

        if 0 <= self.selected_crop_index < len(self.config['crops']):
            del self.config['crops'][self.selected_crop_index]

        self._update_crop_listbox()
        self.update_callback()

    def on_crop_select(self, event):
        selection = event.widget.curselection()
        if selection:
            self.selected_crop_index = selection[0]

    def on_mouse_click(self, event, x, y, flags, param, image, source=None):
        if event == cv.EVENT_LBUTTONDOWN and image is not None:
            if self.temporary_crop_start:
                selected_crop = self.config['crops'][self.selected_crop_index]
                selected_crop['top_left'] = list(self.temporary_crop_start)
                selected_crop['bottom_right'] = [x, y]
                self.temporary_crop_start = None
            else:
                self.temporary_crop_start = (x, y)

    def apply_filter(self, image):
        if not self.config['crops']:
            return image

        final_mask = np.zeros(image.shape[:2], dtype=np.uint8)

        for crop in self.config['crops']:
            top_left, bottom_right = crop['top_left'], crop['bottom_right']
            crop_mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv.rectangle(crop_mask, tuple(top_left), tuple(bottom_right), 255, -1)
            final_mask = cv.bitwise_or(final_mask, crop_mask)

        return cv.bitwise_and(image, image, mask=final_mask)

    def serialize_config(self):
        return {
            "type": self.__class__.__name__,
            "config": {"crops": self.config['crops']}
        }

class BlockFilter(CropFilter):
    def __init__(self):
        super().__init__()

    def configure(self, mode='Block'):
        return super().configure(mode)
    
    def apply_filter(self, image):
        if not self.config['crops']:
            return image

        # Start with a mask that covers the whole image
        final_mask = np.ones(image.shape[:2], dtype=np.uint8) * 255

        for crop in self.config['crops']:
            top_left, bottom_right = crop['top_left'], crop['bottom_right']
            # Set the cropped areas to zero (black) in the mask
            cv.rectangle(final_mask, tuple(top_left), tuple(bottom_right), 0, -1)

        # Apply the inverted mask to keep the rest of the image
        return cv.bitwise_and(image, image, mask=final_mask)

class BlackFilter(BaseFilter):
    """Keeps only the black pixels. Assumes the image is in RGB format"""
    def __init__(self):
        super().__init__()
    
    def configure(self):
        pass
    
    def apply_filter(self, image):
        # Create a mask where black pixels are marked
        # Assuming the image is in RGB format
        try:
            black_pixels_mask = (image[:, :, 0] == 0) & \
                                (image[:, :, 1] == 0) & \
                                (image[:, :, 2] == 0)
        except IndexError:
            self.info['error'] = "Image is not in RGB format"
            return image

        # Create an empty image in grayscale format
        filtered_image = np.zeros(image.shape[:2], dtype=np.uint8)

        # Change black pixels in the original image to white in the filtered image
        filtered_image[black_pixels_mask] = 255

        return filtered_image

class ContourFilter(BaseFilter):
    def __init__(self):
        super().__init__()
        self.config = {
            "min_area": 0,
            "max_area": 100000
        }

    def configure(self):
        Label(self.config_frame, text="Min Contour Area").pack()
        min_area_var = StringVar()
        min_area_var.set(self.config['min_area'])
        min_area_var.trace_add("write", self._on_min_change)
        min_area_entry = Entry(self.config_frame, textvariable=min_area_var)
        min_area_entry.pack()

        Label(self.config_frame, text="Max Contour Area").pack()
        max_area_var = StringVar()
        max_area_var.set(self.config['max_area'])
        max_area_var.trace_add("write", self._on_max_change)
        max_area_entry = Entry(self.config_frame, textvariable=max_area_var)
        max_area_entry.pack()

    def _on_min_change(self, val):
        self.config['min_area'] = int(val)

    def _on_max_change(self, val):
        self.config['max_area'] = int(val)

    def apply_filter(self, image):
        # Check if the image is binary
        if not self._is_binary(image):
            self.info = "Unable to apply ContourFilter; need binary image"
            return image

        # Find contours
        contours, _ = cv.findContours(image, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        self.info = contours

        return image

    def visualise(self, image):
        return image
        # if self.info == {} or type(self.info) == str: # if type is str it's prob the above message
        #     return image

        # # Draw contours on a blank canvas
        # contour_image = np.zeros_like(image)
        # cv.drawContours(contour_image, self.info, -1, (255, 255, 255), thickness=2)

        # return contour_image
    
class SelectiveContourFilter(ContourFilter):
    """Broken, I think it's smth to do with selecting a specific contour blob
    and keeping track of that one specifically"""
    def __init__(self):
        super().__init__()
        self.config['selected_point'] = None

    def on_mouse_click(self, event, x, y, flags, param, image, source=None):
        # Check for left mouse button click event
        if event == cv.EVENT_LBUTTONDOWN:
            self.config['selected_point'] = (x, y)
            self.selected_contour = self._find_contour_at_xy(image, x, y)
            self.update_callback()

    def _find_contour_at_xy(self, image, x, y):
        # Find all contours
        contours, _ = cv.findContours(image, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        # Check if any contour contains the point
        for contour in contours:
            if cv.pointPolygonTest(contour, (x, y), False) >= 0:
                return contour
        return None

    def apply_filter(self, image):
        # Use base class's apply method to find all contours
        contour_image = super().apply(image)

        # Pick the contour based on the saved point in self.config
        selected_point = self.config['selected_point']
        if selected_point is not None:
            x, y = selected_point
            self.selected_contour = self._find_contour_at_xy(image, x, y)
            if self.selected_contour is not None:
                contour_image = np.zeros_like(image)
                cv.drawContours(contour_image, [self.selected_contour], -1, (255, 255, 255), thickness=-1)

        return contour_image

class ContourAreaFilter(ContourFilter):
    """Keep contours with a certain 2D area range"""
    def __init__(self):
        super().__init__()
        self.config = {
            "min_area": 0,
            "max_area": 100000
        }

    def configure(self):
        min_area_slider = Scale(self.config_frame, from_=0, to=20000, orient=HORIZONTAL, label="Min Area", command=self._on_min_change)
        min_area_slider.set(self.config['min_area'])
        min_area_slider.pack()

        max_area_slider = Scale(self.config_frame, from_=0, to=20000, orient=HORIZONTAL, label="Max Area", command=self._on_max_change)
        max_area_slider.set(self.config['max_area'])
        max_area_slider.pack()

    def _on_min_change(self, val):
        self.config['min_area'] = int(val)

    def _on_max_change(self, val):
        self.config['max_area'] = int(val)

    def apply_filter(self, img):
        if not self._is_binary(img):
            return img
        
        contours, _ = cv.findContours(img, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

        mask = np.zeros_like(img)
        for contour in contours:
            area = cv.contourArea(contour)
            if self.config["min_area"] < area < self.config["max_area"]:
                cv.drawContours(mask, [contour], -1, (255, 255, 255), thickness=cv.FILLED)

        result = cv.bitwise_and(img, mask)
        return mask

class ContourCropFilter(CropFilter):
    """It's a crop filter but:"""
    """Keep a contour blob if any part of the blob is in a cropped area"""
    def __init__(self):
        super().__init__()

    def apply_filter(self, image):
        if not self.config['crops'] or not self._is_binary(image):
            return image

        final_image = np.zeros_like(image)
        contours, _ = cv.findContours(image, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        for crop in self.config['crops']:
            top_left, bottom_right = crop['top_left'], crop['bottom_right']
            crop_rect = cv.rectangle(np.zeros_like(image), tuple(top_left), tuple(bottom_right), 255, -1)

            for contour in contours:
                if self.checkContourInCrop(contour, crop_rect):
                    cv.drawContours(final_image, [contour], -1, 255, thickness=cv.FILLED)

        return final_image

    @staticmethod
    def checkContourInCrop(contour, crop_rect):
        for point in contour:
            if crop_rect[point[0][1], point[0][0]] == 255:
                return True
        return False
    
class MorphologyFilter(BaseFilter):
    """Morphological ops with independent kernel width and height.
    A wide flat 'close' (e.g. 13x3) merges letters into solid text lines
    without merging separate lines vertically."""
    OPERATIONS = ['close', 'open', 'dilate', 'erode']

    def __init__(self):
        super().__init__()
        self.config = {'operation': 'close', 'kernel_width': 13, 'kernel_height': 3, 'iterations': 1}

    def configure(self):
        self.operation_var = StringVar(value=self.config['operation'])
        op_frame = Frame(self.config_frame)
        op_frame.pack()
        for op in self.OPERATIONS:
            Radiobutton(op_frame, text=op, variable=self.operation_var, value=op,
                        command=self.on_operation_change).pack(side=LEFT)

        Label(self.config_frame, text="Kernel Width:").pack()
        width_scale = Scale(self.config_frame, from_=1, to=51, orient=HORIZONTAL,
                            command=self.on_width_change)
        width_scale.set(self.config['kernel_width'])
        width_scale.pack()

        Label(self.config_frame, text="Kernel Height:").pack()
        height_scale = Scale(self.config_frame, from_=1, to=51, orient=HORIZONTAL,
                             command=self.on_height_change)
        height_scale.set(self.config['kernel_height'])
        height_scale.pack()

        Label(self.config_frame, text="Iterations:").pack()
        iter_scale = Scale(self.config_frame, from_=1, to=5, orient=HORIZONTAL,
                           command=self.on_iterations_change)
        iter_scale.set(self.config['iterations'])
        iter_scale.pack()

    def on_operation_change(self):
        self.config['operation'] = self.operation_var.get()
        self.update_callback()

    def on_width_change(self, val):
        self.config['kernel_width'] = int(val)
        self.update_callback()

    def on_height_change(self, val):
        self.config['kernel_height'] = int(val)
        self.update_callback()

    def on_iterations_change(self, val):
        self.config['iterations'] = int(val)
        self.update_callback()

    def apply_filter(self, image):
        kernel = cv.getStructuringElement(
            cv.MORPH_RECT, (self.config['kernel_width'], self.config['kernel_height']))
        op = {'close': cv.MORPH_CLOSE, 'open': cv.MORPH_OPEN,
              'dilate': cv.MORPH_DILATE, 'erode': cv.MORPH_ERODE}[self.config['operation']]
        return cv.morphologyEx(image, op, kernel, iterations=self.config['iterations'])

class ContourHoleFilter(BaseFilter):
    """Keep outer blobs that contain at least min_holes inner contours (holes).
    Dark text on a bright panel makes letter-holes in the mask; clouds and
    walls don't. Run this BEFORE any dilation/closing, since closing fills
    the holes this filter looks for. Kept blobs are output filled solid."""
    def __init__(self):
        super().__init__()
        self.config = {'min_holes': 3, 'min_hole_area': 3}

    def configure(self):
        Label(self.config_frame, text="Min Holes:").pack()
        holes_scale = Scale(self.config_frame, from_=0, to=30, orient=HORIZONTAL,
                            command=self.on_min_holes_change)
        holes_scale.set(self.config['min_holes'])
        holes_scale.pack()

        Label(self.config_frame, text="Min Hole Area:").pack()
        hole_area_scale = Scale(self.config_frame, from_=1, to=100, orient=HORIZONTAL,
                                command=self.on_min_hole_area_change)
        hole_area_scale.set(self.config['min_hole_area'])
        hole_area_scale.pack()

    def on_min_holes_change(self, val):
        self.config['min_holes'] = int(val)
        self.update_callback()

    def on_min_hole_area_change(self, val):
        self.config['min_hole_area'] = int(val)
        self.update_callback()

    def apply_filter(self, image):
        if not self._is_binary(image):
            self.info = "Unable to apply ContourHoleFilter; need binary image"
            return image

        # RETR_CCOMP gives a 2-level hierarchy: outer contours and their holes
        contours, hierarchy = cv.findContours(image, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)

        result = np.zeros_like(image)
        if hierarchy is None:
            return result

        # Count qualifying holes per outer contour
        hole_counts = {}
        for i, h in enumerate(hierarchy[0]):
            parent = h[3]
            if parent != -1 and cv.contourArea(contours[i]) >= self.config['min_hole_area']:
                hole_counts[parent] = hole_counts.get(parent, 0) + 1

        for i, h in enumerate(hierarchy[0]):
            if h[3] == -1 and hole_counts.get(i, 0) >= self.config['min_holes']:
                cv.drawContours(result, contours, i, 255, thickness=cv.FILLED)

        return result

class ContourShapeFilter(BaseFilter):
    """Keep contours whose bounding box looks like a nametag: area, aspect
    ratio (width/height) and extent (contour area / bbox area) in range.
    Emits kept bounding boxes as info and draws them in visualise."""
    def __init__(self):
        super().__init__()
        self.config = {
            'min_area': 100,
            'max_area': 20000,
            'min_aspect': 1.0,
            'max_aspect': 8.0,
            'min_extent': 0.3
        }

    def configure(self):
        min_area_slider = Scale(self.config_frame, from_=0, to=20000, orient=HORIZONTAL,
                                label="Min Area", command=self.on_min_area_change)
        min_area_slider.set(self.config['min_area'])
        min_area_slider.pack()

        max_area_slider = Scale(self.config_frame, from_=0, to=50000, orient=HORIZONTAL,
                                label="Max Area", command=self.on_max_area_change)
        max_area_slider.set(self.config['max_area'])
        max_area_slider.pack()

        min_aspect_slider = Scale(self.config_frame, from_=0.1, to=15.0, resolution=0.1,
                                  orient=HORIZONTAL, label="Min Aspect (w/h)",
                                  command=self.on_min_aspect_change)
        min_aspect_slider.set(self.config['min_aspect'])
        min_aspect_slider.pack()

        max_aspect_slider = Scale(self.config_frame, from_=0.1, to=15.0, resolution=0.1,
                                  orient=HORIZONTAL, label="Max Aspect (w/h)",
                                  command=self.on_max_aspect_change)
        max_aspect_slider.set(self.config['max_aspect'])
        max_aspect_slider.pack()

        min_extent_slider = Scale(self.config_frame, from_=0.0, to=1.0, resolution=0.05,
                                  orient=HORIZONTAL, label="Min Extent",
                                  command=self.on_min_extent_change)
        min_extent_slider.set(self.config['min_extent'])
        min_extent_slider.pack()

    def on_min_area_change(self, val):
        self.config['min_area'] = int(val)
        self.update_callback()

    def on_max_area_change(self, val):
        self.config['max_area'] = int(val)
        self.update_callback()

    def on_min_aspect_change(self, val):
        self.config['min_aspect'] = float(val)
        self.update_callback()

    def on_max_aspect_change(self, val):
        self.config['max_aspect'] = float(val)
        self.update_callback()

    def on_min_extent_change(self, val):
        self.config['min_extent'] = float(val)
        self.update_callback()

    def apply_filter(self, image):
        if not self._is_binary(image):
            self.info = "Unable to apply ContourShapeFilter; need binary image"
            return image

        contours, _ = cv.findContours(image, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        result = np.zeros_like(image)
        kept_boxes = []
        for contour in contours:
            area = cv.contourArea(contour)
            if not (self.config['min_area'] <= area <= self.config['max_area']):
                continue

            x, y, w, h = cv.boundingRect(contour)
            aspect = w / h
            extent = area / (w * h)
            if not (self.config['min_aspect'] <= aspect <= self.config['max_aspect']):
                continue
            if extent < self.config['min_extent']:
                continue

            cv.drawContours(result, [contour], -1, 255, thickness=cv.FILLED)
            kept_boxes.append((x, y, w, h))

        self.info = {'bboxes': kept_boxes} if kept_boxes else {}
        return result

    def visualise(self, image):
        if not self.info or 'bboxes' not in self.info:
            return image

        if len(image.shape) == 2:
            image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)

        for x, y, w, h in self.info['bboxes']:
            cv.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

        return image

class CannyEdgeDetector(BaseFilter):
    def __init__(self):
        super().__init__()
        self.config = {
            'Threshold1': 100,
            'Threshold2': 200,
            'ApertureSize': 3,
            'L2Gradient': False
        }

    def configure(self):
        Label(self.config_frame, text="Threshold1:").pack()
        threshold1_scale = Scale(self.config_frame, from_=0, to=255, orient=HORIZONTAL,
                                 command=lambda val: self.on_threshold1_change(val))
        threshold1_scale.set(self.config['Threshold1'])
        threshold1_scale.pack()

        Label(self.config_frame, text="Threshold2:").pack()
        threshold2_scale = Scale(self.config_frame, from_=0, to=255, orient=HORIZONTAL,
                                 command=lambda val: self.on_threshold2_change(val))
        threshold2_scale.set(self.config['Threshold2'])
        threshold2_scale.pack()

        Label(self.config_frame, text="Aperture Size:").pack()
        aperture_size_scale = Scale(self.config_frame, from_=3, to=7, resolution=2, orient=HORIZONTAL,
                                    command=lambda val: self.on_aperture_size_change(val))
        aperture_size_scale.set(self.config['ApertureSize'])
        aperture_size_scale.pack()

        self.l2_gradient_var = IntVar(value=self.config['L2Gradient'])
        l2_gradient_check = Checkbutton(self.config_frame, text="L2 Gradient",
                                        variable=self.l2_gradient_var,
                                        command=self.on_l2_gradient_change)
        l2_gradient_check.pack()

    def on_threshold1_change(self, val):
        self.config['Threshold1'] = int(val)
        self.update_callback()

    def on_threshold2_change(self, val):
        self.config['Threshold2'] = int(val)
        self.update_callback()

    def on_aperture_size_change(self, val):
        self.config['ApertureSize'] = int(val)
        self.update_callback()

    def on_l2_gradient_change(self):
        self.config['L2Gradient'] = bool(self.l2_gradient_var.get())
        self.update_callback()

    def apply_filter(self, image):
        return cv.Canny(image,
                            self.config['Threshold1'],
                            self.config['Threshold2'],
                            apertureSize=self.config['ApertureSize'],
                            L2gradient=self.config['L2Gradient'])
    
class GaussianBlur(BaseFilter):
    def __init__(self):
        super().__init__()
        self.config = {'Kernel Size': 5}

    def configure(self):
        Label(self.config_frame, text="Kernel Size:").pack()
        kernel_size_scale = Scale(self.config_frame, from_=1, to=31, resolution=2, orient=HORIZONTAL,
                                  command=self.on_kernel_size_change)
        kernel_size_scale.set(self.config['Kernel Size'])
        kernel_size_scale.pack()

    def on_kernel_size_change(self, val):
        self.config['Kernel Size'] = int(val)
        self.update_callback()

    def apply_filter(self, image):
        # Ensure the kernel size is odd
        kernel_size = int(self.config['Kernel Size'])
        if kernel_size % 2 == 0:
            kernel_size += 1

        # Apply Gaussian Blur
        blurred_image = cv.GaussianBlur(image, (kernel_size, kernel_size), 0)
        return blurred_image

class MeanFilter(BaseFilter):
    """Take mean of last n images"""
    def __init__(self):
        super().__init__()
        self.config = {'num_images': 5}
        self.images_queue = deque(maxlen=self.config['num_images'])

    def configure(self):
        # Create a slider for configuring the number of images
        Label(self.config_frame, text="Number of Images:").pack()
        num_images_scale = Scale(self.config_frame, from_=1, to=10, resolution=1, orient=HORIZONTAL,
                                 command=self.on_num_images_change)
        num_images_scale.set(self.config['num_images'])
        num_images_scale.pack()

    def on_num_images_change(self, val):
        self.config['num_images'] = int(val)
        self.images_queue = deque(maxlen=self.config['num_images'])  # Reset the queue with new maxlen
        self.update_callback()

    def apply_filter(self, image):
        self.images_queue.append(image)

        # Calculate the mean of images in the queue
        if len(self.images_queue) > 0:
            mean_image = np.mean(self.images_queue, axis=0).astype(np.uint8)
            return mean_image
        else:
            return image

class MaskFilter(BaseFilter):
    def __init__(self):
        super().__init__()
        self.screenshot = None

    def configure(self):
        pass

    def apply_filter(self, filtered_screenshot):
        if self.screenshot is None:
            return

        if not self._is_binary(filtered_screenshot):
            return

        masked_image = cv.bitwise_and(self.screenshot, self.screenshot, mask=filtered_screenshot)

        return masked_image
    
class CoordDetectorOCR(CropFilter):
    def __init__(self):
        super().__init__()
        from paddleocr import PaddleOCR
        self.ocr = PaddleOCR(
            use_textline_orientation=True,
            lang='en',
            )

    def apply_filter(self, image):
        image = super().apply_filter(image)
        my_ocr = self.ocr.predict(image)
        try:
            self.info = self._extract_coords(my_ocr[0])
        except:
            self.info = {}
        return image

    @staticmethod
    def _extract_coords(ocr_result):
        if ocr_result is None:
            return {}

        nums = '-.1234567890'
        coords = {}
        for i, text in enumerate(ocr_result['rec_texts']):
            try:
                coord = float(''.join(ch for ch in text if ch in nums))
            except ValueError:
                continue
            if i == 0:
                coords['x'] = coord
            elif i == 1:
                coords['y'] = coord
            elif i == 2:
                coords['z'] = coord
            elif i == 3:
                coords['h'] = coord

        return coords
    
class paddleOCR(CropFilter):
    def __init__(self):
        super().__init__()
        from paddleocr import PaddleOCR
        self.ocr = PaddleOCR(
            use_textline_orientation=True,
            lang='en',
            )

    def apply_filter(self, image):
        image = super().apply_filter(image)
        my_ocr = self.ocr.predict(image)
        result = my_ocr[0]
        texts = result['rec_texts']
        scores = result['rec_scores']
        polys = result['rec_polys']
        if texts:
            self.info = [
                [poly.tolist() if hasattr(poly, 'tolist') else poly, (text, score)]
                for poly, text, score in zip(polys, texts, scores)
            ]
        else:
            self.info = None
        return image
    
from thefuzz import fuzz

class CogNametagDetectorOCR(paddleOCR):
    SELLBOTS = ['Cold Caller', 'Telemarketer', 'Name Dropper', 'Glad Hander']
    CASHBOTS = ['Short Change', 'Penny Pincher', 'Tightwad', 'Bean Counter', 'Number Cruncher']
    LAWBOTS = ['Bottomfeeder', 'Bloodsucker', 'Double Talker', 'Ambulance Chaser']
    BOSSBOTS = ['Flunky', 'Pencil Pusher', 'Yesman', 'Micromanager']
    COGS = SELLBOTS + CASHBOTS + LAWBOTS + BOSSBOTS

    LEVELS = [f'Level{i}' for i in range(1, 13)]

    def __init__(self):
        super().__init__()

    def apply_filter(self, image):
        image = super().apply_filter(image)

        if self.info is None:
            return image

        # Update self.info with desired data structure
        self.info = [
            {
                'text': textbox[1][0],
                'x_left': textbox[0][0][0],
                'x_right': textbox[0][1][0],
                'y_top': textbox[0][0][1],
                'y_bot': textbox[0][2][1],
                'y_center': (textbox[0][0][1] + textbox[0][2][1]) / 2
            } 
            for textbox in self.info
        ]

        self._group_texboxes()

        # Fuzzy matching to find the cog names
        ratio_thresh = 60
        for grouped_textbox in self.info:

            max_cog = None
            max_ratio = 0

            for cog in self.COGS:

                for text in grouped_textbox['texts']:
                    ratio = fuzz.ratio(text, cog)
                    if ratio > max_ratio:
                        max_cog = cog
                        max_ratio = ratio

            grouped_textbox['cog'] = (max_cog, max_ratio) if max_ratio >= ratio_thresh else (None, 0)

        for grouped_textbox in self.info:

            max_level = None
            max_ratio = 0

            for level in self.LEVELS:

                for text in grouped_textbox['texts']:
                    ratio = fuzz.ratio(text, level)
                    if ratio > max_ratio:
                        max_level = level
                        max_ratio = ratio

            grouped_textbox['level'] = (max_level, max_ratio) if max_ratio >= ratio_thresh else (None, 0)

        return image
    
    def visualise(self, image):
        if self.info is None:
            return image

        for grouped_textbox in self.info:
            if grouped_textbox['cog'][0] == None:
                continue

            color = (0, 255, 0)
            
            image = cv.rectangle(
                image,
                (int(grouped_textbox['x_left']), int(grouped_textbox['y_top'])),
                (int(grouped_textbox['x_right']), int(grouped_textbox['y_bot'])),
                color=color,
                thickness=2
            )

            image = cv.putText(
                image, 
                text=str(grouped_textbox['cog']), 
                org=(int(grouped_textbox['x_left']), int(grouped_textbox['y_top'] - 20)), 
                fontFace=cv.FONT_HERSHEY_COMPLEX,
                fontScale=.5,
                color=color
            )

            image = cv.putText(
                image, 
                text=str(grouped_textbox['level']), 
                org=(int(grouped_textbox['x_left']), int(grouped_textbox['y_top'])), 
                fontFace=cv.FONT_HERSHEY_COMPLEX,
                fontScale=.5,
                color=color
            )

        return image
    
    def _group_texboxes(self):    
        """
        Now, we want to group together nearby textboxes.
        Here, I define two "nearby" textboxes as: 
        - their x values overlap,
        - their mean y values do not differ by more than y_thresh pixels.
        """
        
        y_thresh = 20
        
        groups = []

        for textbox in self.info:
            found_group = False
            for group in groups:
                # Check x overlap
                if textbox['x_left'] <= group['x_right'] and textbox['x_right'] >= group['x_left']:
                    # x values overlap
                    # Find the nearest textbox in the group in terms of y_center
                    nearest_textbox = min(group['textboxes'], key=lambda tb: abs(tb['y_center'] - textbox['y_center']))
                    y_diff = abs(textbox['y_center'] - nearest_textbox['y_center'])
                    if y_diff <= y_thresh:
                        # Add textbox to group
                        group['textboxes'].append(textbox)
                        # Update group's x_left and x_right
                        group['x_left'] = min(group['x_left'], textbox['x_left'])
                        group['x_right'] = max(group['x_right'], textbox['x_right'])
                        group['y_top'] = min(group['y_top'], textbox['y_top'])
                        group['y_bot'] = max(group['y_bot'], textbox['y_bot'])
                        found_group = True
                        break  # Found a group, break the loop
            if not found_group:
                # Create new group
                new_group = {
                    'x_left': textbox['x_left'],
                    'x_right': textbox['x_right'],
                    'y_top': textbox['y_top'],
                    'y_bot': textbox['y_bot'],
                    'textboxes': [textbox]
                }
                groups.append(new_group)

        # Update self.info to contain grouped text
        self.info = []
        for group in groups:
            group_texts = [tb['text'] for tb in group['textboxes']]
            self.info.append({
                'texts': group_texts,
                'x_left': group['x_left'],
                'x_right': group['x_right'],
                'y_top': group['y_top'],
                'y_bot': group['y_bot']
            })

    
[[ [[616.0, 247.0], [678.0, 247.0], [678.0, 258.0], [616.0, 258.0]] , ('Cold Calle', 0.9664681553840637)], 
 [ [[623.0, 259.0], [672.0, 259.0], [672.0, 270.0], [623.0, 270.0]] , ('Sellbot', 0.9769295454025269)], 
 [ [[625.0, 270.0], [670.0, 270.0], [670.0, 280.0], [625.0, 280.0]] , ('Level3', 0.9625901579856873)]]