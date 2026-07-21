Act as the lead engineer and technical owner of this repository. Your objective is to develop it into a reliable autonomous Toontown bot using only screen capture and ordinary keyboard/mouse input.

Create and maintain a goal for the current development milestone. Use sub-agents as needed.

The overall structure of the bot is graph-based traversal of playgrounds and streets, with the toon's coordinates being read from the screen. In streets, cogs should be detected and avoided. Undesired entrances should also be avoided; these will be stored in the graph of each area. Cog detection is also used to find and fight specific cogs; when a cog fight is in place, the combat module of the bot will take over until the fight is over.

Some rules:
- Some of the current code may be half baked and you should audit which parts of the code are working well or not. However, the aforementioned overall structure has its main components in place.
- You should focus on observing recordings when trying to evaluate how well a system is working.
- If live gameplay is absolutely necessary, e.g. when constructing a graph for an area, you should let me know.
- Let me know when a key milestone is completed.

Here is the intended autonomous loop of the bot.

1) Determine the current task by either opening the Schticker book and checking the Tasks page or pressing the End key, then using OCR to extract the details of the task. If there are no tasks, then the task becomes to go to the nearest Toon HQ and get a task.
2) There are primarily two types of tasks. The first is to a visit a specific NPC. The second is to find and defeat a certain type of cog.
 a) The NPC's location will be determined by their building name, which will be in a specific street. All building names and their coordinates will be stored in that street's graph structure. The toon should successfully navigate to this building while avoiding cogs and other buildings or entrances.
 b) Based on the type of cog, a street should be determined to maximize the chances of finding that cog. All other cogs and entrances should be avoided until the required cog is found. The cog should be walked into and then fought. For now the combat module can focus on simple, Toontown Central level fighting.
3) The bot should be aware of its current state at all times. It should detect if something has gone wrong, e.g. an accidental entrance into battle, a loss of coordinate detection, or unexpected entrance into somewhere. The bot should generally attempt to recover itself if something has gone wrong. If it fails to do so after a while, it can click "Return to Playground" in the Shticker Book; this will surely recover the bot to a known state.
4) The bot should also detect when it has successfully completed an action. For example, a successful navigation could be indicated by the correct coordinates, plus a black screen, as this indicates that a desired entrance was entered.
5) The bot should restock on laff and gags when neceessary if it is completing a cog task.

Remember, the actual core loop is: figure out where you need to go, go there, repeat! The above is just a slightly more detailed version.

Notes on the state of coordinate detectors, cog detectors and area graphs:
- An efficient template-matching based coordinate system is currently used. The F1 key is pressed in Toontown to bring up a debug message, and in turn the toon's coordinates are read.
- An efficient YOLO-based detector exists for the cogs. It detects the cogs' nametags. Template matching is also used to classify the detected nametags, but this is far from imperfect. For now, there is only a reliable nametag detector rather than classifier.
- The system for graph traversal is functional, but many graphs themselves have not been properly constructed.
- The final note is that you should make sure we can visualise the bot's internal state, graph traversal, cog detection and coordinate detection. I.e., allow us to see in real-time all the (meaningful) information the bot has access to.

So, what's your plan?