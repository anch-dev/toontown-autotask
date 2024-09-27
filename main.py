import cv2 as cv
import numpy as np
from window_capture import WindowCapture
from time import sleep
from apply_filter import ApplyFilter
import pyautogui as pg
import json
import networkx as nx
from math import sqrt
import time
from text_recognition import CoordsDetector
import asyncio

class Bot:
    def __init__(self):
        self.wincap = WindowCapture('Toontown Rewritten')
        self.black_detector_active = False

    async def monitor_black_screen(self):
        while True:
            print("monitoring...")
            await asyncio.sleep(.01) 
            screenshot = self.wincap.screenshot
            if screenshot is None:
                continue

            percent_black = np.sum(np.all(screenshot == 0, axis=-1)) / (screenshot.shape[0] * screenshot.shape[1])

            if percent_black > .95: 
                print("im black")
                self.final_node_reached = False  # Reset the flag 
                # return  # Stop monitoring when the screen is black
    
    async def main(self):
        self.wincap.start()

        if not self.black_detector_active:
            asyncio.create_task(self.monitor_black_screen())
            self.black_detector_active = True

        coords_det = CoordsDetector()
        map = MapVisualiser()

        G = load_graph_to_networkx('graphs.json', 'ttc')
        graph_img = map.draw_graph(G)
        graph_img_copy = graph_img.copy()

        # The bot's position
        bot_pos = None

        # Minimap related
        path_calculated = False
        angle_thresh = 15 # degrees
        stop_to_turn_thresh = 45 # degrees
        node_reached_thresh = 10 # radius
        target = 'loopylane'

        pg.PAUSE = 0
        #sleep(2)
        while True:
            if self.wincap.screenshot is None:
                continue
            screenshot = self.wincap.screenshot

            await asyncio.sleep(0)
            
            try:
                pg.press('f1')
                bot_pos = coords_det.get_coords(screenshot)
                map_viz = map.draw_arrow(graph_img_copy.copy(), bot_pos)
                cv.imshow('', map_viz)

                # if 'h' not in bot_pos:
                #     bot_pos['h'] # trigger error
                #     bot_pos = None

                bot_pos['h']
            except Exception as e:
                # print(f'Coord detection error: {e}')
                bot_pos = None

            # ----- initialise -----
            if not bot_pos:
                continue

            if not path_calculated:
                path = calculate_path(G, start_point=(bot_pos['x'], bot_pos['y']), final_node_label=target)
                path_calculated = True
                next_node_idx = 0
                next_node_pos = G.nodes[path[next_node_idx]]['pos']

            next_node_y = next_node_pos[1]
            next_node_x = next_node_pos[0]

            # ----- turning logic -----
            def convert_angle(angle):
                """
                Converts `angle` from frame1 to frame2, where

                - frame1: +y; [0, 360); ccw
                - frame2: +x; (-180, 180]; ccw

                Good luck deciphering the notation!!!
                """

                # Convert [0, 360) to (-180, 180]
                angle -= 180
                if angle == -180:
                    angle = 180

                # Convert into frame2
                if -180 < angle <= -90:
                    return angle + 270
                else:
                    return angle - 90
                
            def angle_difference(a1, a2):
                diff = a1 - a2
                normalized_diff = ((diff + 180) % 360) - 180
                return normalized_diff
            
            targ_angle = np.arctan2((next_node_y - bot_pos['y']), (next_node_x - bot_pos['x'])) * 180/np.pi

            bot_angle = convert_angle(bot_pos['h'])

            angle = angle_difference(bot_angle, targ_angle)

            # print(f'{next_node_pos=}, {angle=}, {bot_angle=}, {targ_angle=}')

            def turn_left():
                pg.keyUp('right')
                pg.keyDown('left')

            def turn_right():
                pg.keyUp('left')
                pg.keyDown('right')

            def stop_turning():
                pg.keyUp('left')
                pg.keyUp('right')

            if np.abs(angle) > stop_to_turn_thresh:
                pg.keyUp('up')
            else:
                pg.keyDown('up')

            # If angle negative, turn left
            if angle < -angle_thresh:
                turn_left()
            elif angle > angle_thresh:
                turn_right()
            else:
                stop_turning()

            # ----- update next node -----
            if distance((bot_pos['x'], bot_pos['y']), next_node_pos) <= node_reached_thresh:
                if path[next_node_idx] == path[-1]:
                    pg.keyUp('up') # Leads to toon blipping forward every few seconds
                    stop_turning()
                    print('final node reached!')
                    
                else:
                    next_node_idx += 1
                    next_node_pos = G.nodes[path[next_node_idx]]['pos']

            
            
            key = cv.waitKey(1)
            if key == ord('q'):
                self.wincap.stop()
                cv.destroyAllWindows()
                break

# def calc_angle_to_target(pos, direction, target_pos):
#     def unit_vector(vector):
#         return vector / np.linalg.norm(vector)
    
#     def angle_between(v1, v2):
#         return np.arctan2(v1[1], v1[0]) - np.arctan2(v2[1], v2[0])
    
#     direction_to_targ = (target_pos[0] - pos[0], target_pos[1] - pos[1])

#     return angle_between(direction_to_targ, direction)

# def calc_angle_to_targ(player_pos, player_dir, target_pos):
#     """
#     Calculate the angle from the player's direction to the target.

#     Parameters:
#     player_pos (tuple): The (x, y) position of the player.
#     player_dir (tuple): The (x, y) direction vector of the player.
#     target_pos (tuple): The (x, y) position of the target.

#     Returns:
#     float: The angle in degrees from the player's direction to the target.
#            The range is between -180 and 180, where negative indicates a left turn.
#     """
#     # Convert tuples to numpy arrays for vector operations
#     player_pos = np.array(player_pos)
#     player_dir = np.array(player_dir)
#     target_pos = np.array(target_pos)

#     # Calculate the normalized direction vectors
#     target_dir = target_pos - player_pos
#     target_dir_normalized = target_dir / np.linalg.norm(target_dir)
#     player_dir_normalized = player_dir / np.linalg.norm(player_dir)

#     # Calculate the angle using the dot product and cross product (or determinant)
#     angle_cos = np.dot(player_dir_normalized, target_dir_normalized)
#     angle_sin = np.cross(player_dir_normalized, target_dir_normalized)

#     # Calculate the angle in radians, and then convert to degrees
#     angle = np.arctan2(angle_sin, angle_cos)

#     return angle

def load_graph_to_networkx(file_path, graph_name):
    with open(file_path, 'r') as file:
        data = json.load(file)
    
    if graph_name not in data:
        print(f"Graph '{graph_name}' not found in the file.")
        return None

    G = nx.Graph()
    nodes = data[graph_name]['nodes']
    edges = data[graph_name]['edges']

    for node in nodes:
        G.add_node(node['id'], pos=(node['x'], node['y']), label=node['label'])

    for edge in edges:
        G.add_edge(edge['start'], edge['end'], weight=edge['distance'])

    return G

def distance(p1, p2):
    return sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def calculate_path(G, start_point, final_node_label):
    if G is None:
        print("Graph is not loaded.")
        return []

    final_node = None
    
    # Find node id with `final_node_label`
    for node, data in G.nodes(data=True):
        if data['label'] == final_node_label:
            final_node = node

    if not final_node:
        print(f'there is no node with label "{final_node_label}"')
        return
    
    # Find the nearest node to the start point
    nearest_node = None
    min_distance = float('inf')
    for node, data in G.nodes(data=True):
        dist = distance(start_point, data['pos'])
        if dist < min_distance:
            nearest_node = node
            min_distance = dist

    print(f'nearest_node={nearest_node}, pos={G.nodes[nearest_node]['pos']}')

    if nearest_node is None:
        print("No nearest node found.")
        return []

    # Calculate shortest path
    try:
        path = nx.shortest_path(G, source=nearest_node, target=final_node, weight='weight')
        return path
    except nx.NetworkXNoPath:
        print("No path found.")
        return []

class MapVisualiser:
    def __init__(self):
        self.scale_x, self.scale_y = 1, 1

    def _transform(self, coords: tuple[float, float]) -> tuple[int, int]:
        """
        Translate and scale coordinates so points appear in nice places in the UI.
        """
        # The scale implementation is wrong; it assumes coords are centered about (0,0)
        x = self.scale_x * (coords[0] + self.translate_x)
        y = self.scale_y * (coords[1] + self.translate_y)

        y = self._reflect_y_axis(y, about=self.center_y)
        return (int(x), int(y))
    
    def _reflect_y_axis(self, y, about):
        return 2 * about - y

    def draw_graph(self, G, image_size=(481, 640, 3)):
        """
        Draw networkX graph G using openCV.
        """
        img = np.ones(image_size, np.uint8) * 255

        # Calculate center of image
        self.center_x = image_size[1] // 2
        self.center_y = image_size[0] // 2

        # Find mean x,y of node
        sum_x = sum(data['pos'][0] for _, data in G.nodes(data=True))
        sum_y = sum(data['pos'][1] for _, data in G.nodes(data=True))
        num_nodes = len(G.nodes)

        mean_x = sum_x / num_nodes
        mean_y = sum_y / num_nodes

        # Everything must be translated by these
        # So that the map is centered and visually useful
        self.translate_x = self.center_x - mean_x
        self.translate_y = self.center_y - mean_y

        # Draw circles for nodes
        for _, data in G.nodes(data=True):
            center = self._transform(data['pos'])

            cv.circle(img, center=center, radius=5, color=(255,0,0), thickness=-1)
            cv.putText(img, text=f'{data['pos']}', org=center, fontFace=cv.FONT_HERSHEY_COMPLEX,
                       fontScale=0.3, color=(0,0,0))

        # Draw lines for edges
        for data in G.edges(data=True):
            start_node, end_node, _ = data
            pt1 = self._transform(G.nodes[start_node]['pos'])
            pt2 = self._transform(G.nodes[end_node]['pos'])
            cv.line(img, pt1=pt1, pt2=pt2, color=(0,255,0), thickness=2)

        return img
    
    def draw_arrow(self, img, coords):
        """
        Draw arrow representing bot's position and direction.
        """
        pt1 = self._transform((coords['x'], coords['y']))
        pt1_x, pt1_y = pt1

        # pt2
        arrow_length = 10
        theta = coords['h'] - 270
        pt2_x = int(pt1_x + arrow_length * np.cos(theta * np.pi / 180))
        pt2_y = int(pt1_y + arrow_length * np.sin(theta * np.pi / 180))
        pt2_y = self._reflect_y_axis(pt2_y, about=pt1_y)
        pt2 = (pt2_x, pt2_y)

        cv.arrowedLine(img, pt1, pt2, color=(0,0,255), thickness=2, tipLength=0.5)

        return img

def draw_path_on_image(G, path, image_size=(481, 640, 3)):
    # Create a blank image
    img = np.zeros(image_size, np.uint8)

    if not path or G is None:
        print("No path or graph provided.")
        return img

    # Draw the path
    for i in range(len(path) - 1):
        node_start = path[i]
        node_end = path[i + 1]

        if node_start not in G or node_end not in G:
            print(f"Node {node_start} or {node_end} not in the graph.")
            continue

        start_pos = G.nodes[node_start]['pos']
        end_pos = G.nodes[node_end]['pos']

        # Draw line for the edge
        cv.line(img, start_pos, end_pos, (0, 255, 0), 2)

        # Draw circles for the nodes
        cv.circle(img, start_pos, 5, (255, 0, 0), -1)
        cv.circle(img, end_pos, 5, (255, 0, 0), -1)

        # Draw node numbers
        cv.putText(img, str(node_start), (start_pos[0] + 10, start_pos[1] + 10), 
                   cv.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv.LINE_AA)
        cv.putText(img, str(node_end), (end_pos[0] + 10, end_pos[1] + 10), 
                   cv.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv.LINE_AA)

    return img

def mean_coord(image):
    # Ensure the image is in grayscale
    if len(image.shape) > 2:
        image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    # Get the indices of all pixels that are white (value 255)
    y_coords, x_coords = np.where(image == 255)

    # Calculate the mean coordinates
    if len(x_coords) > 0 and len(y_coords) > 0:
        mean_x = np.mean(x_coords)
        mean_y = np.mean(y_coords)
        return mean_x, mean_y
    else:
        return None  # Return None if there are no white pixels
    
def calc_centroid(contour):
    M = cv.moments(contour)
    return int(M['m10'] / M['m00']), int(M['m01'] / M['m00'])

def find_largest_blob(binary_image, n):
    # Find all contours in the binary image
    contours, _ = cv.findContours(binary_image, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    # Calculate the area of each contour and sort them in descending order
    contours = sorted(contours, key=cv.contourArea, reverse=True)

    # Check if n is within the range of available contours
    if n - 1 >= len(contours) or n <= 0:
        return binary_image

    # Create a new blank image
    nth_largest_blob = np.zeros_like(binary_image)

    # Draw the n-th largest contour (n-1 in zero-indexed Python)
    cv.drawContours(nth_largest_blob, [contours[n - 1]], -1, (255, 255, 255), -1)

    return nth_largest_blob

def visualise(binary_images):
    colors = [(0,0,255), (255,0,0), (0, 255, 0), (0, 128, 255), (0,255,255), (0,255,128)]
    viz = np.zeros_like(cv.cvtColor(binary_images[0], cv.COLOR_GRAY2BGR))
    for i, img in enumerate(binary_images):
        viz[img != 0] = colors[i]
    return viz

if __name__ == "__main__":
    bot = Bot()

    asyncio.run(bot.main())