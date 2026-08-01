current key issues with bot:

- hits fishing pod, gets stuck in same few locations on streets. test each street to see where
- lack of cog-panel based identity verification during battle (therefore inaccurate task state; task verification likely not required after a good implementation of this)
- (minor) upon running due to low gags, a gag restock is not performed
- (new) major delay after cog battle to re-acquire coordinates
- successful RUN may sometimes be proceeded by "Go Home" -> "Back to Playground"
- bot probably can't handle going sad well
- (minor) coordinate bubble shifting up and down still leads to x coordinates being lost
- 1 example seen: indoor bot failure did not lead to recovery pipeline
- bot does not do wiggling when coords are known but stuck
- bot did not attempt back-to-playground after failing to enter door for a long time. an even better recovery strategy would be to travel to a nearby building and try again
- also, bot sometimes fails to enter even with good door coordinates. 
- fix silly street graph position PLZ
- incorrect door entry leads to "mission complete" rather than unexpected door entry.
- bot once failed to click clearly available gags
- bot sometimes decides not to return to pg when it enters recovering laff mode....
- (important) after returning task to toonhq, the toon may bump into officer again prompting task selection, confusing the bot