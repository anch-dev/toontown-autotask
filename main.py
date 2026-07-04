import cv2 as cv
import numpy as np
from window_capture import WindowCapture
from time import sleep
from apply_filter import FilterApplier
import pyautogui as pg
import json
import networkx as nx
from math import sqrt
import time
import asyncio
from map_vis import MapVisualiser

class ListNode:
    def __init__(self, data):
        self.data = data
        self.next = None 

def ll_from_list(data):
    head = ListNode(data[0])
    current = head
    for i in range(1, len(data)):
        current.next = ListNode(data[i])
        current = current.next
    return head

class Bot:
    def __init__(self):
        self.wincap = WindowCapture('Toontown Rewritten')
        self.black_detector_active = False
        self.graph_lock = asyncio.Lock()
        self.path_calculated = False
        self.target = 'loopylane'
        
        self.cog_det = FilterApplier('cog-06-10-range_based')
        self.coords_det = FilterApplier('coord-detector') # 'coord-street'
        self.coord_det_req = 15 # Coordinate must be detected n times to confirm we are in walkable
        self.coord_det_count = 0

        self.cog_thresh = 1500

        self.targets = [13, 1] * 2
        self.locations = ['ttc', 'loopylane']
        self.idx = -1

    async def monitor_black_screen(self):
        while True:
            await asyncio.sleep(.01) 
            screenshot = self.wincap.screenshot
            if screenshot is None:
                continue

            percent_black = np.sum(np.all(screenshot == 0, axis=-1)) / (screenshot.shape[0] * screenshot.shape[1])

            if percent_black > .95: 
                stop_bot()

                self.path_calculated = False
                self.target = 'ttc-tunnel'
                self.coord_det_count = 0
                await self.update_graph('loopylane2')

                return
    
    async def update_graph(self, location):
        async with self.graph_lock:
            self.G = load_graph_to_networkx('graphs.json', location)
            self.map = MapVisualiser()
            self.graph_img = self.map.draw_graph(self.G)
            self.graph_img_copy = self.graph_img.copy()
    
    def detect_cogs(self, screenshot):
        # Get binary image of predicted cog pixels
        cogs, _ = self.cog_det.apply(screenshot)

        # cv.imshow('cogs', cogs)
        # cv.waitKey(1)

        # Find the largest cog
        contours, _ = cv.findContours(cogs, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        if contours:
            contour_areas = [cv.contourArea(contour) for contour in contours]
            largest_contour = contours[np.argmax(contour_areas)]
            largest_contour_area = max(contour_areas)
            try:
                cog_centroid = calc_centroid(largest_contour)
            except ZeroDivisionError:
                # Happens if the contour is one pixel or a line
                return None, None
            
            return cog_centroid, largest_contour_area
        
        return None, None
    
    async def main(self):
        self.wincap.start()

        asyncio.create_task(self.monitor_black_screen())
        # asyncio.create_task(self.avoid_cogs())

        await self.update_graph('seaweedstreet')

        # The bot's position
        bot_pos = None

        # Navigation settings
        angle_thresh = 15 # degrees
        stop_to_turn_thresh = 60 # 45 # degrees
        node_reached_thresh = 10 # radius

        pg.PAUSE = 0
        while True:
            if self.wincap.screenshot is None:
                continue
            screenshot = self.wincap.screenshot
            cv.imshow('', screenshot)

            await asyncio.sleep(0)
            
            try:
                pg.press('f1')
                _, bot_pos = self.coords_det.apply(screenshot)
                bot_pos = bot_pos['CoordDetectorOCR.0']
                map_viz = self.map.draw_arrow(self.graph_img_copy.copy(), bot_pos)
                cv.imshow('', map_viz)

                bot_pos['h'] # make sure it works
            except Exception as e:
                print(f'Coord detection error: {e}')
                bot_pos = None

            if bot_pos:
                self.coord_det_count += 1
                print(f'{bot_pos=}')
            else:
                continue
            
            # ----- initialise -----
            if self.coord_det_count < self.coord_det_req:
                print(f'coord_det_count={self.coord_det_count}')
                continue

            print(f'{self.target=}')

            # Fix the camera
            if not self.path_calculated:
                if self.target == 'loopylane':
                    await press_tab(5)
                elif self.target == 'mml-tunnel':
                    await press_tab(3)
                    self.coords_det = FilterApplier('coord-defaultcam-font=1.0')
                        
            if not self.path_calculated:
                self.idx += 1
                if self.idx == len(self.targets):
                    print("done done done done")
                    continue
                target = self.targets[self.idx]
                location = self.locations[self.idx]
                if type(target) == str:
                    path = self.calculate_path(bot_pos=bot_pos, final_node_label=target)
                elif type(target) == int:
                    path = self.calculate_path(bot_pos=bot_pos, final_node_id=target)
                self.path_calculated = True
                next_node_idx = 0
                next_node_pos = self.G.nodes[path[next_node_idx]]['pos']

            next_node_y = next_node_pos[1]
            next_node_x = next_node_pos[0]

            # ----- cog -----
            def avoid_cog(cog_x):
                screen_mid = self.wincap.w // 2
                pg.keyDown('up')
                if cog_x < screen_mid:
                    turn_right()
                else:
                    turn_left()

            cog_centroid, cog_area = self.detect_cogs(screenshot)
            if cog_area is not None and cog_area > self.cog_thresh:
                avoiding_cog = True
                print(f'{cog_centroid=}, {cog_area=}')
            else:
                avoiding_cog = False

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

            def navigate():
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

            if avoiding_cog:
                avoid_cog(cog_centroid[0])
            else:
                navigate()

            # navigate()

            # ----- update next node -----
            if distance((bot_pos['x'], bot_pos['y']), next_node_pos) <= node_reached_thresh:
                if path[next_node_idx] == path[-1]:
                    stop_bot()
                    print('final node reached!')
                    self.path_calculated = False
                    
                else:
                    next_node_idx += 1
                    next_node_pos = self.G.nodes[path[next_node_idx]]['pos']         
            
            key = cv.waitKey(1)
            if key == ord('q'):
                self.wincap.stop()
                cv.destroyAllWindows()
                break

    def calculate_path(self, bot_pos, final_node_label=None, final_node_id=None):
        start_point = (bot_pos['x'], bot_pos['y'])

        if final_node_id and final_node_label:
            raise ValueError("You cannot pick both a final_node_id and final_node_label. Pick one.")

        if self.G is None:
            raise ValueError("Graph is not loaded.")

        final_node = None 

        # Find node id with `final_node_label`
        for node, data in self.G.nodes(data=True):
            if final_node_label is not None:
                if data['label'] == final_node_label:
                    final_node = node
                    break
            if final_node_id is not None:
                if node == final_node_id:
                    final_node = node
                    break

        if final_node is None:
            raise ValueError(f'There is no node with label "{final_node_label}"')

        # Find the orthogonal projection onto the nearest edge and add node
        start_node = self.add_node_on_edge(start_point)

        print(f'start_node={start_node}, pos={self.G.nodes[start_node]["pos"]}')

        # Calculate shortest path
        path = nx.shortest_path(self.G, source=start_node, target=final_node, weight='weight')
        return path

    def add_node_on_edge(self, coord):
        min_dist = float('inf')
        closest_edge = None
        closest_projection = None

        for u, v, data in self.G.edges(data=True):
            pos_u = self.G.nodes[u]['pos']
            pos_v = self.G.nodes[v]['pos']

            projection, t = self.project_point_onto_segment(coord, pos_u, pos_v)

            if 0 <= t <= 1:
                dist = distance(coord, projection)
                if dist < min_dist:
                    min_dist = dist
                    closest_edge = (u, v)
                    closest_projection = projection
            else:
                # If projection is outside the segment, consider the endpoints
                dist_u = distance(coord, pos_u)
                dist_v = distance(coord, pos_v)
                if dist_u < min_dist:
                    min_dist = dist_u
                    closest_edge = None
                    closest_projection = pos_u
                if dist_v < min_dist:
                    min_dist = dist_v
                    closest_edge = None
                    closest_projection = pos_v

        if closest_edge is None:
            # Projection falls on a node
            for node, data in self.G.nodes(data=True):
                if data['pos'] == closest_projection:
                    return node
            # Add new node at the closest projection point
            new_node_id = max(self.G.nodes()) + 1  # Assuming integer node IDs
            self.G.add_node(new_node_id, pos=closest_projection)
            return new_node_id
        else:
            # Create a new node at the projection point
            new_node_id = max(self.G.nodes()) + 1  # Assuming integer node IDs
            self.G.add_node(new_node_id, pos=closest_projection)

            # Remove the original edge
            u, v = closest_edge
            self.G.remove_edge(u, v)

            # Add new edges with updated weights
            dist_u_new = distance(self.G.nodes[u]['pos'], closest_projection)
            dist_new_v = distance(closest_projection, self.G.nodes[v]['pos'])
            self.G.add_edge(u, new_node_id, weight=dist_u_new)
            self.G.add_edge(new_node_id, v, weight=dist_new_v)
            return new_node_id

    def project_point_onto_segment(self, P, A, B):
        # Compute vectors
        A = np.array(A)
        B = np.array(B)
        P = np.array(P)
        AB = B - A
        AP = P - A
        ab_squared = np.dot(AB, AB)

        if ab_squared == 0:
            t = 0
        else:
            t = np.dot(AP, AB) / ab_squared

        projection = A + t * AB
        return projection.tolist(), t
    
def turn_left():
    pg.keyUp('right')
    pg.keyDown('left')

def turn_right():
    pg.keyUp('left')
    pg.keyDown('right')

def stop_turning():
    pg.keyUp('left')
    pg.keyUp('right')

def stop_bot():
    pg.keyUp('up')
    stop_turning()

async def press_tab(n):
    for _ in range(n):
        pg.press('tab')
        await asyncio.sleep(.1)    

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

# def visualise(binary_images):
#     colors = [(0,0,255), (255,0,0), (0, 255, 0), (0, 128, 255), (0,255,255), (0,255,128)]
#     viz = np.zeros_like(cv.cvtColor(binary_images[0], cv.COLOR_GRAY2BGR))
#     for i, img in enumerate(binary_images):
#         viz[img != 0] = colors[i]
#     return viz

if __name__ == "__main__":
    bot = Bot()

    asyncio.run(bot.main())