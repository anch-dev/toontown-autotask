import pyautogui as pg
from window_capture import WindowCapture
from states import *

pg.PAUSE = 0

class ToonBot:
    def __init__(self) -> None:
        self.wincap = WindowCapture('Toontown Offline')
        self.wincap.start()
        self.facing_x = self.wincap.w // 2
<<<<<<< HEAD
        self.running = True
        self.kb_access = True

        self.state = None

        self.start()

    def start(self):
        #self.start_moving()
        self.state = StreetNavigation(self, 'loopylane')
        self.state.enter()
        
=======
        self.state = StreetNavigation(self)

>>>>>>> parent of e0a548e (commit before refactor)
    def mainloop(self):
        while True:
            screenshot = self.wincap.screenshot
            if screenshot is None:
                continue

            self.state.update(screenshot)
<<<<<<< HEAD
            #self.visualize()

        self.stop_moving()

    def visualize(self):
        for viz_name, viz in self.state.visualizations.items():
            try:
                cv.imshow(viz_name, viz)
            except Exception as e:
                print(f"visualisation_err={e}")
                
        key = cv.waitKey(1)
        if key == ord('q'):
            self.wincap.stop()
            cv.destroyAllWindows()
            self.running = False
=======
>>>>>>> parent of e0a548e (commit before refactor)

    def start_moving(self):
        pg.keyDown('up')

    def stop_moving(self):
        pg.keyUp('up')

    def turn_right(self):
        pg.keyDown('right')
        pg.keyUp('left')

    def turn_left(self):
        pg.keyDown('left')
        pg.keyUp('right')

    def stop_turning(self):
        pg.keyUp('right')
        pg.keyUp('left')

    def toggle_minimap(self):
        pg.press('alt')

if __name__ == '__main__':
    bot = ToonBot()
    bot.mainloop()