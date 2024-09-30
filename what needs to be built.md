what needs to be built?

we want an agent that:

- starts at ttc playground
- goes to toonhq member
- selects task
- goes to the right NPC while avoiding cogs

ultimately, all this requires is:

- creating a graph for a street
- creating virtual edges for target and end nodes

do we want the bot to be able to talk to toonhq npc? well, it's going to have to talk to the task's npc; if we don't build this, then we can only implement going inside the building. but that's fine!

speaking of, going inside the building might face some challenges. as we know, the red dots are skewed from where the doors actually are.

fully deskewing would involve having three toontasks in the same street
- explore how the deskewing works (I forgor)
- see if corporate trash lets you set specific tasks

if not, it's not feasible to get three tts in the same street. 

### commands used

~setQuestTier
~setTaskCarryLimit
~WhoCares

-------------------------

ALRIGHT, we have come to a decision regarding the street coordinates.

we must write down the coordinate of each door of each street. yikes yikes yikes. karan will do it xd

THEN:
- create distinction between door and non-door nodes
- fucking figure it out

----------------------

30-09-2024

We're making rapid progress let's go. Who's we?

Switching to asyncio was a great idea lol.

# We need to implement the cog detector

Okay, so the detector itself is ready. We just need to implement it now.

we need a way to switch cameras when the new walkable area is loaded. we **could** technically do this as soon as we see a coord detection. BUT we need a more robust initial coord detection scheme. E.g. we're officially walkable if "coords are detected for a full second, and the detected coords are all similar".

in fact, we could keep it super simple: don't even bother checking if they are similar, and dont bother with time-based measurements; it should suffice to check that we detected a coord 10 times.