import tkinter as tk

from ttbot.paths import ASSETS, GRAPHS_JSON
from tkinter import filedialog
from PIL import Image, ImageTk
import json, os
import math
from ttbot.capture.window_capture import WindowCapture
import cv2
# from text_recognition import CoordsDetector
import pyautogui as pg
import keyboard
import numpy as np

class Node:
    def __init__(self, x, y, label=None):
        self.x = x
        self.y = y
        self.connections = []
        self.label = label

    def distance(self, other):
        return math.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)

class Application(tk.Tk):
    SCREEN_H = 600
    SCREEN_W = 1000

    def __init__(self):
        super().__init__()
        self.title("Pathfinding Tool")
        self.geometry(f"{self.SCREEN_W}x{self.SCREEN_H + 300}")

        self.nodes = []

        # Canvas for the minimap image
        self.canvas = tk.Canvas(self, bg="white", width=self.SCREEN_W, height=self.SCREEN_H)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.canvas.bind("<Button-1>", self.on_canvas_left_click)
        # self.canvas.bind("<Button-2>", self.on_canvas_middle_click)
        self.canvas.bind("<Button-3>", self.on_canvas_right_click)
        self.temp_node = None

        self.translate_x, self.translate_y = 0, 0
        self.bg_image = None

        """Coordinate calibration"""
        save_image_button = tk.Button(self, text='Save Background')
        save_image_button.pack(side=tk.BOTTOM)
        
        load_calibration_button = tk.Button(self, text='Load Calibration', command=self.load_affine_transform)
        load_calibration_button.pack(side=tk.BOTTOM)

        save_calibration_button = tk.Button(self, text='Save Calibration', command=self.save_affine_transform)
        save_calibration_button.pack(side=tk.BOTTOM)

        self.calibrate_button = tk.Button(self, text='Calibrate', command=self.calibrate_coords)
        self.calibrate_button.pack(side=tk.BOTTOM)

        # Create Entry widgets for coordinates
        self.entry_x = tk.Entry(self)
        self.entry_y = tk.Entry(self)

        self.entry_x.pack(side=tk.BOTTOM)
        self.entry_y.pack(side=tk.BOTTOM)

        calibration_label = tk.Label(self, text='vvv calibration vvv')
        calibration_label.pack(side=tk.BOTTOM)

        self.calib_stage = 0
        self.waiting_for_click = False
        self.game_coords = []
        self.canvas_coords = []

        self.affine_A = np.array([[1, 0], [0, 1]]) # identity
        self.affine_t = np.array([0, 0])
        
        """Saving and loading graphs"""
        # Button to save the graph to JSON
        self.save_button = tk.Button(self, text="Save Graph", command=self.save_graph)
        self.save_button.pack(side=tk.BOTTOM)

        # Entry to name the filter preset
        self.preset_name_entry = tk.Entry(self)
        self.preset_name_entry.pack()

        # Button to load existing graph from JSON
        self.load_button = tk.Button(self, text="Load Graph", command=self.load_graph)
        self.load_button.pack(side=tk.BOTTOM)

        """Take screenshot"""
        self.screenshot_button = tk.Button(self, text="Screenshot", command=self.take_screenshot)
        self.screenshot_button.pack(side=tk.BOTTOM)

        """Coordinate detection"""
        # Coordinates detector
        # self.coords_det = CoordsDetector()
        self.wincap = WindowCapture('Toontown Rewritten')
        #self.wincap.start()

        # Button to read coordinates and add node
        # self.read_coords_button = tk.Button(self, text="Read Coords", command=self.on_read_coords_button_click)
        # self.read_coords_button.pack(side=tk.BOTTOM)
        # NOTE: just use f1

        self.first_node = None
        self.prev_node = None

        """Shortcut for reading coordinates"""
        hotkey = '#'
        keyboard.add_hotkey(hotkey, self.on_read_coords_button_click)
        keyboard.add_hotkey(hotkey, lambda: print(f'{hotkey} pressed'))
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        """Add label to node"""
        add_label_button = tk.Button(self, text='Add Label', command=self.add_label_to_node)
        add_label_button.pack(side=tk.TOP)

        """Toggle automatic path"""
        self.toggle_path = tk.BooleanVar()
        self.toggle_path.set(True)

        self.toggle_path_button = tk.Checkbutton(self, text="Auto-path", variable=self.toggle_path, command=self.switch_auto_path)
        self.toggle_path_button.pack(side=tk.BOTTOM)

    def switch_auto_path(self):
        pass

    def calibrate_coords(self):
        # Get in game coord
        if self.calib_stage <= 2:
            x, y = self.entry_x.get(), self.entry_y.get()
            x, y = float(x), float(y)
            self.game_coords.append([x, y])
            print(f'game_coords.append({x, y})')

            print(f'click on canvas (stage={self.calib_stage})')
            self.waiting_for_click = True

        elif self.calib_stage == 3:
            self.game_coords = np.array(self.game_coords)
            self.canvas_coords = np.array(self.canvas_coords).astype(np.float32)

            print(f'{self.game_coords=}')
            print(f'{self.canvas_coords=}')

            # the following code uses a response in the following:
            # https://stackoverflow.com/questions/22954239/given-three-points-compute-affine-transformation
            # it calculates affine transformation matrix given three pairs
            ins, out = self.canvas_coords, self.game_coords
            
            # calculations
            l = len(ins)
            B = np.vstack([np.transpose(ins), np.ones(l)])
            D = 1.0 / np.linalg.det(B)
            entry = lambda r,d: np.linalg.det(np.delete(np.vstack([r, B]), (d+1), axis=0))
            M = [[(-1)**i * D * entry(R, i) for i in range(l)] for R in np.transpose(out)]
            A, t = np.hsplit(np.array(M), [l-1])
            t = np.transpose(t)[0]
            # output
            print("Affine transformation matrix:\n", A)
            print("Affine transformation translation vector:\n", t)

            print("TESTING:")
            for p, P in zip(np.array(ins), np.array(out)):
                image_p = np.dot(A, p) + t
                result = "[OK]" if np.allclose(image_p, P) else "[ERROR]"
                print(p, " mapped to: ", image_p, " ; expected: ", P, result)

            self.affine_A, self.affine_t = A, t

    def calibration_click_received(self, event):
        self.canvas_coords.append([event.x, event.y])
        print(f'canvas_coords.append({event.x, event.y})')
        self.waiting_for_click = False
        self.calib_stage += 1

        self.entry_x.delete(0, tk.END)
        self.entry_y.delete(0, tk.END)

    def on_closing(self):
        # Make sure to clean up the keyboard hook when closing the app
        keyboard.unhook_all_hotkeys()
        #self.wincap.stop()
        self.destroy()

    def on_read_coords_button_click(self):
        # Capture screenshot
        # self.wincap.start()
        # self.wincap.screenshot = None
        # while self.wincap.screenshot is None:
        #     pass
        # screenshot = self.wincap.screenshot
        # self.wincap.stop()

        # # Get coordinates from CoordsDetector
        # try:
        #     coords = self.coords_det.get_coords(screenshot)
        #     print(coords)
        #     x, y, _, _ = coords.values()
        # except:
        #     print('Failed to detect coordinates.')
        #     return

        # # Add new node
        # node = Node(x, y)
        # if not self.first_node:
        #     print(f'Draw first node')
        #     self.first_node = node
            
        #     # For drawing
        #     self.translate_x = self.SCREEN_W // 2 - x
        #     self.translate_y = self.SCREEN_H // 2 - y
        # else:
        #     node.connections.append(self.prev_node)
        #     print('Draw node')

        # self.nodes.append(node)
        # self.prev_node = node

        # self.draw_canvas()

        pass

    @staticmethod
    def _reflect_y_axis(y, about):
        return 2 * about - y
    
    def _coord_to_canvas(self, coords: tuple[float, float]) -> tuple[int, int]:
        """
        Convert in-game coordinates into canvas coordinates.
        """        
        # Translate coords to center.
        x = (coords[0] + self.translate_x)
        y = (coords[1] + self.translate_y)

        # Reflect about y axis.
        y = self._reflect_y_axis(y, about=self.SCREEN_H // 2)

        return (int(x), int(y))
    
    def _canvas_to_coord(self, canvas_coords: tuple[int, int]) -> tuple[int, int]:
        """
        Converts canvas coordinates into in-game coordinates.
        """
        # Reflect about y axis.
        x, y = canvas_coords
        y = self._reflect_y_axis(y, about=self.SCREEN_H // 2)

        # Do the opposite of the above translation.
        x -= self.translate_x
        y -= self.translate_y

        return (int(x), int(y))
    
    def _canvas_to_coord(self, canvas_coords: tuple[int, int]) -> tuple[float, float]:
        canvas_coords = np.array(canvas_coords)
        x, y = np.dot(self.affine_A, canvas_coords) + self.affine_t
        return (float(x), float(y))

    def _coord_to_canvas(self, coords: tuple[float, float]) -> tuple[int, int]:
        coords = np.array(coords)

        inv_A = np.linalg.inv(self.affine_A)
        
        x, y = np.dot(inv_A, coords - self.affine_t)

        return (float(x), float(y))

    def take_screenshot(self):
        self.wincap.start()
        self.wincap.screenshot = None
        while self.wincap.screenshot is None:
            pass
        screenshot = self.wincap.screenshot
        self.wincap.stop()

        rgb_screenshot = cv2.cvtColor(screenshot, cv2.COLOR_BGR2RGB)
        pil_screenshot = Image.fromarray(rgb_screenshot)

        self.bg_image = ImageTk.PhotoImage(pil_screenshot)

        self.draw_canvas()

    def save_bg_image(self):
        pil_image = ImageTk.getimage(self.bg_image)

        image_name = self.preset_name_entry.get()

        pil_image.save(str(ASSETS / 'graph_tool_bgs' / f'{image_name}.png'))

    def load_bg_image(self):
        image_name = self.preset_name_entry.get()

        try:
            pil_screenshot = Image.open(str(ASSETS / 'graph_tool_bgs' / f'{image_name}.png'))
        except:
            print('could not load image')
            return

        self.bg_image = ImageTk.PhotoImage(pil_screenshot)
        self.draw_canvas()

    def draw_canvas(self):
        self.canvas.delete(tk.ALL)
        
        # Draw background image
        if self.bg_image:
            # Calculate the coordinates for centering the image
            x = (self.SCREEN_W / 2) - (self.bg_image.width() / 2)
            y = (self.SCREEN_H / 2) - (self.bg_image.height() / 2)

            self.canvas.create_image(int(x), int(y), anchor=tk.NW, image=self.bg_image)
        
        # Draw graph
        for node in self.nodes:
            draw_x1, draw_y1 = self._coord_to_canvas((node.x, node.y))
            radius = 3
            color = 'red' if node == self.temp_node else 'blue'
            self.canvas.create_oval(draw_x1 - radius, draw_y1 - radius, draw_x1 + radius, draw_y1 + radius, fill=color)
            self.canvas.create_text(draw_x1, draw_y1 - 10, text=node.label)
            for conn in node.connections:
                draw_x2, draw_y2 = self._coord_to_canvas((conn.x, conn.y))
                self.canvas.create_line(draw_x1, draw_y1, draw_x2, draw_y2)

    def on_canvas_left_click(self, event):
        # if we're in the middle of calibration
        if self.waiting_for_click:
            self.calibration_click_received(event)
            return

        for node in self.nodes:
            radius = 5
            node_x, node_y = self._coord_to_canvas((node.x, node.y))
            if abs(node_x - event.x) <= radius and abs(node_y - event.y) <= radius:
                if self.temp_node:  # If temp_node exists, we are already making a connection
                    # Check if a connection between these two nodes already exists
                    if node not in self.temp_node.connections:
                        node.connections.append(self.temp_node)
                        self.temp_node.connections.append(node)

                        # Useful for autopath
                        self.prev_node = node
                    self.temp_node = None
                    self.draw_canvas()
                    return
                else:
                    # Otherwise, we set the current node as temp_node to make a connection
                    self.temp_node = node
                    self.draw_canvas()
                    return

        # If we're not clicking on an existing node and no connection is in progress,
        # create a new node.
        # If auto-path enabled, connect the new node to prev node.
        if not self.temp_node:
            node_coords = self._canvas_to_coord((event.x, event.y))
            print(f'canvas_coords={event.x, event.y}')
            print(f'game_coords={node_coords}')
            node = Node(*node_coords)
            if self.toggle_path.get():
                if self.prev_node is not None:
                    node.connections.append(self.prev_node)
                    self.prev_node.connections.append(node)
            self.prev_node = node
            self.nodes.append(node)

        self.draw_canvas()

    def on_canvas_right_click(self, event):
        for node in self.nodes:
            radius = 5
            node_x, node_y = self._coord_to_canvas((node.x, node.y))
            if abs(node_x - event.x) <= radius and abs(node_y - event.y) <= radius:
                if self.prev_node == node:
                    self.prev_node = None
                for conn in node.connections:
                    conn.connections.remove(node)
                    # You may also want to delete the line visually from the canvas.
                self.nodes.remove(node)
                self.draw_canvas()
                return
            
    def add_label_to_node(self):
        # If node is clicked i.e. temp_node exists
        if self.temp_node:
            node_name = self.preset_name_entry.get()
            self.temp_node.label = node_name
            self.temp_node = None
            self.draw_canvas()

    def save_affine_transform(self):
        transform_name = self.preset_name_entry.get()
        if not transform_name:
            print("Please enter a name for the transform.")
            return
        
        list_A, list_t = self.affine_A.tolist(), self.affine_t.tolist()

        transform_data = {'A': list_A, 't': list_t}

        self._update_json(file_path='affine_transforms.json',
                          data_name=transform_name,
                          data=transform_data)
        
        # also save current bg image because why not
        self.save_bg_image()
        
    def load_affine_transform(self):
        with open('affine_transforms.json', 'r') as infile:
            affine_transform_data = json.load(infile)

        transform_name = self.preset_name_entry.get()

        if transform_name not in affine_transform_data:
            print(f'transform "{transform_name}" does not exist')
            return
        
        data = affine_transform_data[transform_name]

        self.affine_A = np.array(data['A'])
        self.affine_t = np.array(data['t'])

        print('loaded affine transform')
        print(f'{self.affine_A=}')
        print(f'{self.affine_t=}')

        # also load the correct background image if it exists
        self.load_bg_image()
    
    def save_graph(self):
        graph_name = self.preset_name_entry.get()
        if not graph_name:
            print("Please enter a name for the graph.")
            return
        
        graph_data = {'nodes': [], 'edges': []}
        for idx, node in enumerate(self.nodes):
            graph_data['nodes'].append({
                'id': idx,
                'x': node.x,
                'y': node.y,
                'label': node.label
            })

            for conn in node.connections:
                conn_idx = self.nodes.index(conn)
                # To avoid duplicate edges, we'll ensure that start < end.
                start, end = min(idx, conn_idx), max(idx, conn_idx)
                edge_data = {
                    'start': start,
                    'end': end,
                    'distance': node.distance(conn)
                }
                if edge_data not in graph_data['edges']:
                    graph_data['edges'].append(edge_data)

        file_path = str(GRAPHS_JSON)

        self._update_json(file_path, graph_name, graph_data)

    def _update_json_fake_and_lame(self, file_path, data_name, data):
        # Check if the file exists and update or add the preset
        if os.path.exists(file_path):
            with open(file_path, 'r+') as file:
                data = json.load(file)

                # Update if the preset already exists, else add a new preset
                if data_name in data:
                    data[data_name] = data
                else:
                    data.update({data_name: data})

                # Write the updated data back to the file
                file.seek(0)
                json.dump(data, file, indent=4)
                file.truncate()
        else:
            # Create a new file with the preset
            with open(file_path, 'w') as file:
                json.dump({data_name: data}, file, indent=4)

    def _update_json(self, file_path, data_name, data):
        if os.path.exists(file_path):
            with open(file_path, 'r+') as file:
                file_data = json.load(file)

                if data_name in file_data:
                    file_data[data_name] = data
                else:
                    file_data.update({data_name: data})

                file.seek(0)
                json.dump(file_data, file, indent=4)
                file.truncate()
        else:
            with open(file_path, 'w') as file:
                print(f'{data_name=}')
                print(f'{data=}')

                json.dump({data_name: data}, file, indent=4)
        print(f'Saved {data_name} to {file_path}')

    def load_graph(self):
        graph_name = self.preset_name_entry.get()

        with open(GRAPHS_JSON, "r") as infile:
            all_graph_data = json.load(infile)

        # Retrieve the specific graph data using the graph name
        graph_data = all_graph_data.get(graph_name)

        # print(f'{graph_name=}, {graph_data=}')

        # Clear the canvas and node list first
        self.nodes = []
        self.prev_node = None

        # Load nodes
        for node_data in graph_data['nodes']:
            node = Node(node_data['x'], node_data['y'], node_data['label'])
            self.nodes.append(node)

        # Load edges/connections
        for edge_data in graph_data['edges']:
            start_node = self.nodes[edge_data['start']]
            end_node = self.nodes[edge_data['end']]
            
            if end_node not in start_node.connections:
                start_node.connections.append(end_node)
                end_node.connections.append(start_node)
                
        self.draw_canvas()

if __name__ == "__main__":
    app = Application()
    app.mainloop()

    # How to create the affine transformations
    """
    1. input coordinates (the bottom one is x, top one is y, sorry)
    2. click calibrate
    3. repeat this three more times
    4. click calibrate again, then save the calibration.
    """