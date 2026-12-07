# Watch a living world

The best way to learn ALIEN is to watch a world that already lives. Before you change anything, learn to read what happens on the screen. This chapter shows how to choose a world, look around, control time, follow a single creature and read the statistics of the whole population.

If you have followed [Getting started](getting-started.md), *Evolution/Presets/Hanging Garden/Base* is open. If you still see the welcome scene, start with the next section.

## Choose a world

Worlds are opened in the **Browser**. Press **Alt+B** to open it. If it is already open behind this window, click it instead, because **Alt+B** closes an open **Browser**. If the filter field above the pictures still contains text, for example *Hanging Garden/Base*, delete it to see all worlds.

The **Featured** workspace of the **Simulations** tab holds the worlds of the ALIEN project. The **Community** workspace lists them too, together with the worlds that other users have shared. Each picture shows the folder of a world above its name. The folders of the Featured worlds sort them by purpose:

- *Evolution/Presets* contains prepared evolution experiments. *Base* is the starting world of an experiment. The worlds in *Variations* are modified versions of it, for example *Evolution/Presets/Hanging Garden/Variations/Predator* adds a predator species.
- *Evolution/Results* contains snapshots of these experiments after long runs. They show what evolution has produced.
- *Artwork* contains scenes designed for their look. *Initial* is the starting point of a scene, and *Snapshot* shows the same scene after it has grown.
- *Engine Demo* demonstrates the physics engine, for example paper marbling with fluids in *Engine Demo/Marbled Paper*.

Click a picture once to see the description of the world in the right column, together with its **World size** and its number of **Objects**. Worlds with fewer objects usually run faster.

Double-click the picture or click **Open** to open the world. ALIEN downloads it and replaces the current world at once. It does not ask and does not save the current world. The **Browser** stays open, so press **Alt+B** to close it. Every world opens paused. Press **Space** to run it.

Good worlds to start with:

| World | What it shows | Objects |
| --- | --- | ---: |
| *Evolution/Presets/Hanging Garden/Base* | A garden regrows under gravity and wind, and creatures evolve from a few seed cells to feed on it. | 157 K |
| *Evolution/Presets/Matrix/Base* | 100 chambers with plants and small tube creatures. It has the fewest objects in this list. | 39 K |
| *Evolution/Presets/Vortices/Base* | Four vortices swirl around glowing radiation sources. Green grazers live on the energy particles of these sources, and red hunters prey on the grazers. | 259 K |
| *Evolution/Results/Hanging Garden/Snapshot2* | The Hanging Garden world after 134 million time steps. Hook-shaped worms hunt at the bottom. | 261 K |
| *Evolution/Results/Vortices/Snapshot2* | The Vortices world after 38 million time steps. The hunters have compact honeycomb bodies. | 214 K |
| *Artwork/Orbital Reef/Snapshot* | A fantasy reef in space, fully grown after 73,000 time steps. | 136 K |

While the **Browser** is closed, the name of the open world appears at the right end of the menu bar. Click it to show the world in the **Browser** again.

> **Note:** If the **Browser** stays empty, ALIEN may not reach the ALIEN server. [Troubleshooting](troubleshooting.md) explains what to check.

## Look around

The world fills the whole screen behind the windows. Keep the mouse over the world, because mouse input over a window never reaches the world.

![The screen of ALIEN: the world fills the simulation view, and windows float above it](images/ui-layout.png)

- Turn the mouse wheel to zoom in and out.
- Hold the middle mouse button and drag to move the view. Without a middle button, drag the scrollbars at the right and bottom edges of the screen.
- Hold the left mouse button to zoom in continuously and the right mouse button to zoom out. This works in navigation mode, but not in the edit mode that [Follow a creature](#follow-a-creature) introduces.

Windows cover parts of the world. Move a window by its title bar or close the ones you do not need. **F1** hides and shows this documentation, and **Alt+B** opens and closes the **Browser**. **F7** switches between window mode and full screen.

> **Tip:** If this window disappears behind another window, click a visible part of it, or press **F1** twice.

The **Spatial control** window (**Alt+2**) is open at the first start. It shows the **World size**, the **Zoom factor** of the view and its **Center position**. Its tool bar zooms in, zooms out and centers the view on the middle of the world.

The world has no edges. Objects that leave it on one side come back on the opposite side. [Navigating the world](user-interface.md#navigating-the-world) describes all controls of the view.

## Control time

Press **Space** to run or pause the world. The **Temporal control** window (**Alt+1**), which is open at the first start, shows three numbers:

- **Time steps per second** is the current speed. It is 0 while the world is paused.
- **Total time steps** counts all time steps since the world was created, including those before it was saved.
- **Real-time** is how long the world has been running.

To watch details, pause the world and click **Process single time step** in the tool bar. Each click calculates one time step. **Load previous time step** goes back again, up to 20 time steps. The tool bar shows only icons. Hover the mouse over a button to see what it does.

To watch fast events, switch on **Slow down** and choose a speed with the slider next to it, for example 30 TPS. Switch it off again for long runs. [Temporal control](user-interface.md#temporal-control) explains the other functions.

## What you see

Everything in the world consists of small round particles. They form these kinds of matter:

- **Solids** are particles connected into elastic bodies such as rocks and walls.
- **Fluids** flow like liquids or gases and can glow.
- **Energy particles** are small blue dots of free energy that drift through the world. Cells absorb them on contact.
- **Free cells** are organic matter without a genome. Creatures feed on them.
- **Creatures** are networks of connected cells that grow from a genome. Each cell has a cell type that determines its ability, for example to sense, to move or to attack.

The brightness of an object always shows its energy. Its color depends on the **Object coloring** parameter. By default, each object shows its own color, one of ten. Many parameters can be set per color, so objects of different colors can behave differently.

Press **Alt+O** to switch on the **Cell info overlay**. It labels each cell with its cell type, for example **Sensor** or **Muscle**, and also marks solids, fluids and free cells. The labels appear only when you zoom in far: the **Zoom factor** in **Spatial control** must be above 25, or even higher if the user interface is scaled up.

[The cell types at a glance](how-life-works.md#the-cell-types-at-a-glance) lists what each cell type does, and [How life works](how-life-works.md) explains how creatures live and reproduce. [Materials](sandbox.md#materials) describes the kinds of matter.

## Follow a creature

To look at a single creature, use edit mode:

1. If the world runs, press **Space** to pause it.
2. Press **Alt+E** or click the round button in the lower left corner. A tool bar appears next to it.
3. Make sure that **Select and move**, the first icon of the tool bar, is chosen. Hover over an icon to see its name.
4. Click a cell of a creature. This selects the cell together with everything connected to it, and a frame appears around the selection.
5. Press **Alt+P**, or click **Inspect** in the action bar of the selection and choose **Creatures (ALT+P)**. A window shows the **Generation**, the **Num cells** and the **Lineage id** of the creature.
6. Switch on **Autotracking on selection** in the **Spatial control** window and press **Space**. The view now follows the selection, and the values in the window update while the creature lives.

**Generation** counts how often the genome has been passed on to an offspring. Creatures with the same **Lineage id** belong to the same lineage, a group of related creatures. If the creature dies, its window closes.

**Alt+N** opens a window for the clicked cell itself. **Alt+F** opens the genome of the creature in the genome editor. How to change a genome is explained later, in [Change a creature](change-a-creature.md) in **Go further**.

When you are done, press **Esc** to close the inspection windows and **Esc** again to clear the selection. Then press **Alt+E** to return to navigation mode, and switch off **Autotracking on selection** if you no longer need it. Inspection windows are only visible in edit mode.

> **Note:** In a running world, a click on a creature holds it until you release the mouse button, and releasing it while the mouse moves throws it. Pause the world first if you only want to select a creature.

## Watch the population

Press **Alt+3** to open the **Statistics** window. It shows how the whole population develops:

- The cards at the top count the matter of each kind, the creatures and the lineages. **Total energy** adds the **Internal energy** in the world and the **External energy** in a pool outside the world, see [The external energy pool](energy.md#the-external-energy-pool).
- The table in the middle lists the lineages.
- The plots at the bottom show the development over time, for example of **Creatures**, **Avg cells** and **Avg generation**.

**Mode** sets the time range of the plots. **Entire history** also includes the development before the world was saved. **Last time steps** shows only the most recent time steps, between 1,000 and 100,000, which you set with **Steps**. Its plots start empty when a world is opened. The window collects data even while it is closed.

Look at the **Creatures** plot first. A rising curve means that more creatures are born than die. A curve that keeps falling is a warning that the population may die out. A level curve means that births and deaths are in balance.

After enough mutations, a creature founds a new lineage. Watch how many lineages exist and which ones grow. [Watching evolution](evolution.md#watching-evolution) explains how to read lineages, and [Statistics](user-interface.md#statistics) describes the whole window.

## Let it run

Evolution takes hundreds of thousands to millions of time steps. **Time steps per second** tells you how long that takes. At 500 time steps per second, one million time steps take about half an hour. The snapshots in *Evolution/Results* show where long runs can lead. *Evolution/Results/Hanging Garden/Snapshot2*, for example, was saved after 134 million time steps.

For long runs, [console mode](user-interface.md#console-mode) leaves the full power of the graphics card to the simulation:

1. Run the world first. A paused world stays paused in console mode.
2. Choose **View > Console mode** (**Alt+C**). ALIEN hides its window and stops drawing. A console window shows the time step, the speed and the numbers of cells, creatures and lineages.
3. Press **Esc** to return. Press **Q** to quit ALIEN, which saves the world like a normal exit.

When you close ALIEN, it saves the world, and the next start continues it. This is the setting **Settings > Save on exit**, which is on by default. The world opens paused again, so press **Space**.

**Save on exit** only works when ALIEN closes normally. For long runs, also switch on autosave: click **Autosaves** in the left column of the **Browser**, then **Activate autosave** and **Activate** in the dialog. Autosave is off after every start of ALIEN and switches off whenever another world is opened. See [Autosave](files.md#autosave).

## Push the world

1. If the world is paused, press **Space** to run it. Then press **Alt+E** for edit mode.
2. Choose **Apply forces**, the second icon of the tool bar. It is disabled while the world is paused.
3. Hold the left mouse button and drag across the world. The objects under the cursor are pushed in the direction of the movement.

With **Select and move**, you can also throw objects. Click a creature while the world runs, drag it and release the mouse button while you still move the mouse. [Sandbox and editing](sandbox.md) explains all editing tools.

ALIEN keeps a flashback of the world in memory, created automatically when the world is opened. **Load flashback**, the last button in the tool bar of **Temporal control**, returns all objects and the time step to the state of the flashback. [Before you change anything](play-with-parameters.md#before-you-change-anything) explains how to create a flashback yourself and which changes **Load flashback** does not undo.

You can now read a running world. [Play with parameters](play-with-parameters.md) shows how to change its rules and watch how life reacts.
