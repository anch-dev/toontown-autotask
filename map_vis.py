import cv2 as cv
import numpy as np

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