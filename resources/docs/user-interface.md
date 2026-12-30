# The user interface

This chapter is a reference for the screen of ALIEN. The first sections describe the main screen, the controls of the view and of time and the edit mode. The later sections describe the menus, windows and dialogs in detail. If you are new to ALIEN, start with [Getting started](getting-started.md) and [Watch a living world](watch-a-world.md). They show the controls you need first and link here for the details.

![The main parts of the screen](images/ui-layout.png)

## The main screen

The screen consists of a few main parts:

- **Menu bar.** It runs along the top edge and gives access to most functions. The power button at its left end closes ALIEN after a confirmation. While the **Browser** is closed, the right end shows the name of the open simulation. For a simulation from the server, its author and a heart follow the name. Click the name to open the **Browser**.
- **Simulation view.** The world fills the whole screen behind all windows. Scrollbars at the right and bottom edges show which part of the world is visible.
- **Edit mode button.** The round button in the lower left corner switches between navigation mode and edit mode. In edit mode, a tool bar with editing tools appears next to the button.
- **Windows.** Windows float above the simulation view. Mouse input over a window never reaches the world. You can move them by their title bar, resize them at their edges and collapse or close them with the buttons in the title bar. The **Browser**, **Documentation**, **Genome editor**, **Recorder**, **Simulation parameters** and **Statistics** windows also have a maximize button, which makes the window fill the screen below the menu bar. Click it again to restore the size. All windows can be opened again from the menus. The only exceptions are the separate parameter windows created with **Open in new window**, which are opened again from the **Simulation parameters** window.

At the first start, the **Documentation** window is open in front of the **Browser**, and **Temporal control** and **Spatial control** are open as well. Later starts restore the windows as they were at the last exit. Only the documentation opens according to its switch **Show after startup**, see [Documentation](#documentation). The menu entries of the windows and their shortcuts open a window or close it if it is open. For example, **Alt+1** closes **Temporal control** while it is open.

Short messages such as *Run* or *Copied to clipboard* appear briefly in the lower part of the screen. They can be switched off under **View > Message overlay** (Alt+X).

> **Tip:** Most buttons show a tooltip when you hover the mouse over them. Properties and parameters usually have a small question mark icon after their name. Hover the mouse over this icon to read an explanation.

## Navigating the world

The mouse wheel and the middle mouse button control the view in both modes. In navigation mode, the left and right mouse buttons zoom as well:

| Action | Mouse |
| --- | --- |
| Zoom in or out | Turn the mouse wheel |
| Zoom in continuously | Hold the left mouse button |
| Zoom out continuously | Hold the right mouse button |
| Move the view | Hold the middle mouse button and drag |

Zooming keeps the point under the mouse cursor in place. Without a middle mouse button, for example on a touchpad, drag the scrollbars at the right and bottom edges to move the view.

The **Spatial control** window (Alt+2) shows the world size, the zoom factor and the center of the view. It has buttons to zoom in and out, to center the view and to change the world size. While the simulation is running, the **Autotracking on selection** option keeps the selected objects in the middle of the view, which is useful for following a creature. Select the creature in edit mode first, as described in [Follow a creature](watch-a-world.md#follow-a-creature).

The world has no edges. Objects that leave it on one side come back on the opposite side, as if the world were wrapped around a doughnut. The **Borderless rendering** simulation parameter draws the world repeatedly so that the wrap-around becomes visible.

## Running the simulation

The simulation advances in time steps, its smallest unit of time. Press **Space** to run or pause the simulation. Every simulation opens paused: when ALIEN starts, after **Simulation > New** and whenever a simulation is opened or downloaded. The **Temporal control** window (Alt+1) offers further functions:

- **Run** and **Pause** start and stop the simulation.
- **Process single time step** calculates exactly one time step while the simulation is paused. **Load previous time step** undoes it, up to 20 time steps back. This is useful for examining what happens in detail.
- **Create flashback** stores the current world in memory and **Load flashback** returns to it later. There is only one flashback. A new one replaces the previous one, and it is lost when ALIEN closes. **Load flashback** restores all objects and the time step, but it keeps the changes to the simulation parameters, except the **External energy amount** and the positions of moving layers and radiation sources. To undo parameter changes, use the revert buttons in the **Simulation parameters** window. Create a flashback before you try something risky.
- **Time steps per second** shows the current speed. **Total time steps** counts the time steps of the world, and **Real-time** shows how long it has run. Both include the time before the world was saved. **Slow down** limits the speed, for example to watch fast events.
- **Sync with rendering** couples the number of time steps to the number of rendered frames. This gives smooth motion at the cost of speed.

## Edit mode

In edit mode you can select, move, create and change objects. Objects are the particles of matter: solids, fluids, free cells and cells, see [Materials](sandbox.md#materials). Enter edit mode with **Alt+E**, with **Editor > Allow object editing** or with the round button in the lower left corner, and leave it the same way. ALIEN keeps the chosen mode for the next start. The tool bar next to the button shows icons. Hover over an icon to see what it does. The tool bar contains:

- **Select and move.** Click an object to select it. Hold **Ctrl** while clicking to add objects to the selection or to remove them. Drag a rectangle with the right mouse button to select all objects inside it. Drag the selection with the left mouse button to move it. While the simulation runs, you can also throw it. A frame with a rotation handle and a small action bar appears around the selection.
- **Apply forces.** Drag across the world to push the objects under the cursor. This tool works only while the simulation is running.
- **Scissors.** Drag across connections to cut them.
- **Draw freehand** and the shape tools for single objects, rectangles, hexagons, discs, lines, Bezier curves and polygons. They create new matter.
- **MCP server** opens or closes the **MCP server** window, through which an AI agent connects to ALIEN. **Pattern from image** asks for an image file and turns it into a pattern in the middle of the view. **Paste** inserts the copied selection in the middle of the view.
- **Apply to selected objects** and **Apply to entire networks** decide whether edits such as moving, rotating, coloring, copying or deleting affect only the selected objects or the entire networks of connected objects they belong to. By default, edits apply to entire networks. Hold **Shift** to switch to the other choice temporarily. While the simulation runs, dragging and throwing always move entire networks.
- **Glue on contact**, when switched on, connects moved or rotated objects to the objects they touch.

The [Sandbox and editing](sandbox.md) chapter explains these tools in detail.

## Menus

| Menu | Contents |
| --- | --- |
| **Simulation** | New (Ctrl+N), Open (Ctrl+O), Save (Ctrl+S), Save picture, Run and Pause (Space) |
| **Network** | Browser (Alt+B), Login (Alt+L), Logout, Delete user |
| **Windows** | Temporal control (Alt+1), Spatial control (Alt+2), Statistics (Alt+3), Simulation parameters (Alt+4), MCP server (Alt+5), Log (Alt+6) |
| **Editor** | Genome editor (Alt+W), Allow object editing (Alt+E), Inspect objects (Alt+N), Inspect genomes (Alt+F), Inspect creatures (Alt+P), Inspect spawning points (Alt+S), Close inspections and Deselect (Esc), Copy (Ctrl+C), Paste (Ctrl+V), Delete (Del) |
| **View** | Cell info overlay (Alt+O), Message overlay (Alt+X), Render UI (Alt+U), Render simulation (Alt+I), Console mode (Alt+C) |
| **Tools** | Mass operations (Alt+H), Image converter (Alt+Y), Recorder (Alt+V) |
| **Settings** | Save on exit, Dark mode, Display settings, Network settings, Debug mode |
| **Help** | About, Documentation (F1), Privacy policy |

In the **View** menu, **Cell info overlay** (Alt+O) labels each cell with its cell type and also marks solids, fluids and free cells, but only when you zoom in far enough. **Render UI** (Alt+U) fades out all windows and the menu bar. Press **Alt+U** again to bring them back. **Render simulation** (Alt+I) stops drawing the world and shows *Rendering disabled* instead. A running simulation keeps running.

**Settings > Save on exit** is on by default. When ALIEN closes, it saves the current world with its simulation parameters, and the next start continues it. See [Opening and saving](files.md#opening-and-saving).

Press **F7** to switch between window mode and full screen at the desktop resolution. All shortcuts are listed in [Keyboard and mouse](keyboard-and-mouse.md).

## Windows

### Temporal control

Runs, pauses and steps the simulation, manages the flashback and shows the speed. ALIEN also creates a flashback automatically after a simulation is created, opened or downloaded, after the world is resized and after an AI agent applies mass operations to the whole world. See [Running the simulation](#running-the-simulation).

### Spatial control

Shows the world size, the zoom factor and the view center, and offers zoom buttons, autotracking and the zoom sensitivity. The **Resize** button changes the size of the world. See [Navigating the world](#navigating-the-world).

### Statistics

Shows the state of the world at a glance: cards with the numbers of solids, fluids, cells, free cells, energy particles, creatures and lineages as well as the internal and external energy. Below them, a table lists the lineages, which are groups of related creatures. Its color filter counts only the creatures whose genome has no other colors than the selected ones. If a lineage also has creatures with other colors, its total number of creatures follows the counted ones. Each lineage has a button with the DNA icon that opens the genome of one of its counted creatures with the highest generation in the genome editor.

At the bottom of the window, plots show how the number of creatures, the number of [body forms](evolution.md#watching-evolution), the average numbers of cells and genome nodes, the average generation, the average mutation rate and the energy stored in the creatures develop over time. Four further plots show rates per 1,000 time steps: the number of created creatures, how much the genomes change through mutations, the energy gained by attacks and the muscle activity. The last two are averages per creature. The plots cover either the last time steps or the entire history. If no lineage is selected in the table, they show one curve for all creatures that pass the color filter. Otherwise, each selected lineage gets a curve of its own. This window is the main tool for [evolution experiments](evolution.md).

### Simulation parameters

All rules of the world, such as friction, the energy of cells or the strength of attacks, are simulation parameters. Changes take effect at once, even while the simulation runs. The window shows the **base parameters**, which apply everywhere, plus up to 20 **layers** and up to 40 **radiation sources**. A layer overrides parameters in a part of the world and can exert a force field. A radiation source emits energy particles. The filter field finds parameters by name. Each parameter has a revert button with a curved arrow. It is enabled while the value differs from its reference value, usually the value at the time the world was opened, and a click restores that value. [Play with parameters](play-with-parameters.md) suggests experiments, and [Simulation parameters](simulation-parameters.md) describes every parameter.

### MCP server

Starts and stops the built-in server for AI agents, shows the address to connect to and logs every command an agent sends. See [Work with AI agents](ai-agents.md).

### Log

Shows the messages that ALIEN writes, for example when a simulation is loaded. The **Verbose** option shows more details. The same messages are written to the file *log.txt* next to the program.

### Genome editor

Designs and edits genomes, the blueprints of creatures. It shows the genome on the left and the properties of the selected gene or node in the middle. On the right, the **Phenotype** tab shows a live preview of the resulting creature, and the **Gene network** tab shows which genes build which and highlights genes with warnings. To open the genome of a creature in the world, select one of its cells in edit mode and press **Alt+F**, or click the DNA button of a lineage in the **Statistics** window. See [Change a creature](change-a-creature.md), [Your first creature](first-creature.md) and [Genomes and construction](genomes.md).

### Inspection windows

In edit mode, select objects and press **Alt+N** to open an inspection window for each of them. At most 20 inspection windows can be open at the same time. If objects and energy particles are selected together, only the objects get a window. Each window shows all properties: position, velocity, energy, connections, the cell type with its settings and the neural network. Most of them can be edited, but the object id, the connections and almost all creature values, such as the generation, are only displayed. **Alt+P** shows the creature of a selected cell and **Alt+F** opens the genome of that creature in the genome editor. **Alt+S** opens a window for each selected [spawning point](energy.md#spawning-points), a place marked by a circle where new creatures are built from a list of genomes. **Alt+N** leaves spawning points out. Inspection windows are only shown in edit mode. **Esc** closes all of them.

### Browser

Shows the simulations and genomes on the ALIEN server and on this computer. Double-click an entry or click **Open** in the right column to open it. In the gallery, the arrow keys also select an entry and **Enter** opens it. An entry of the server is downloaded first. A simulation replaces the current one at once, without asking and without saving it. It opens paused, and the **Browser** stays open. A genome opens in the genome editor.

The tabs switch between **Simulations** and **Genomes**. The left column lists the workspaces. **My simulations** and **Autosaves** are on this computer, as is **My genomes** on the **Genomes** tab. On the server, **Featured** contains the simulations of the ALIEN project. **Community** contains those shared by users and also lists the Featured entries. **My uploads** contains your own uploads, and **Liked** collects the entries you reacted to.

The middle shows the entries of the selected workspace, either as a gallery with preview pictures or as a table with folders. The filter field above the entries keeps only the entries whose name contains the typed text, folders included, for example *Artwork*. It also searches the author, the description and the other data of an entry. A click selects an entry. The right column then shows its picture, its description and its data and offers everything that can be done with it. For a simulation on the server, the data include the **World size** and the number of **Objects**. Worlds with fewer objects usually run faster. Without a selection, the right column describes the workspace.

For the workspaces of this computer, the row above the entries shows their folder, and **Autosaves** has a second row that switches autosave on and off. **Open simulation** in the tool bar loads a simulation file from any folder. Anyone can give an entry a heart. After logging in, you can also upload your own work. The list at the right edge shows the users of ALIEN. See [Opening and saving](files.md#opening-and-saving), [Autosave](files.md#autosave) and [Sharing in the browser](files.md#sharing-in-the-browser).

### Recorder

Flies the camera along waypoints and records the flight as a video. **Add waypoint** adds a waypoint with the center and zoom of the current view. It is inserted after the selected waypoint, or at the end if none is selected. In the table, the **Duration** of a waypoint is the time in seconds that the camera needs to get there from the previous waypoint. The path between the waypoints is smoothed. **Smoothing** sets how much it cuts the corners, but the first and the last waypoint are always reached unless the flight loops. **Play** flies the path in real time. With **Loop flight**, the camera returns from the last waypoint to the first one within the **Duration** of the first waypoint, and **Play** repeats the flight until **Stop** is pressed. A looped flight cannot be recorded as video. With **Run simulation during flight**, a paused simulation runs during **Play** and **Record video** and is paused again at the end. Without it, a paused simulation stays paused. **Save camera flight** stores the waypoints and the settings in a *.flight.json* file. **Open camera flight** loads them again.

**Record video** writes an MP4 file at the chosen frame rate. The video shows the simulation without the user interface at the size of the view, so full screen mode (F7) gives a large video. The recording continues while ALIEN is minimized, which happens in full screen mode when you switch to another program. On Linux, ffmpeg needs to be installed. The browser version saves the finished video as a download. There, a video can have up to 4096 x 2304 pixels.

The **Time-lapse** of a waypoint speeds up the simulation in the video, but the camera moves as fast as without time-lapse. At 1x, the simulation in the video runs with the **Time steps per second at 1x** from the settings, at 10x with ten times as many. The time-lapse changes smoothly on the way to the next waypoint, so a video can start at normal speed and become faster and faster. Between two frames, ALIEN calculates exactly the time steps the video needs, so the video runs smoothly even if the recording takes longer than the video lasts.

During the flight, the view and the video show the current time-lapse as *temporal* factor and the zoom as *spatial* factor in the lower right corner, for example *temporal: 2.5x*. Switch off **Show time-lapse and zoom** to hide them. The message overlay shows *Playing...* during **Play**, for a looped flight only briefly at the start, and *Recording...* during a recording. It does not appear in the video. **Stop** ends a recording early and keeps the frames recorded so far.

### Documentation

Shows this documentation. **Help > Documentation** (F1) opens and closes it. The column on the left lists the chapters below the part headings **Start here**, **Go further** and **Reference**. Below the open chapter, it lists the sections of that chapter, and a click on a section jumps there. Drag the line between the column and the text to change the width of the column. The search field at the top of the column searches all chapters and lists the sections that contain all the words you type. Below the text of each chapter, buttons open the previous and the next chapter in the order of the table of contents. Links to web pages open in your web browser. At the next start, the window shows the chapter that was open last.

The switch **Show after startup** at the bottom decides whether the documentation opens at the next start. Closing the window does not change it.

> **Tip:** If the documentation is hidden behind another window, the first press of **F1** closes it and the second press brings it back in front.

## Dialogs

- **New simulation** (Ctrl+N) creates an empty world with a given width and height. **Energy** fills the external energy pool. With **Adopt parameters**, the simulation parameters of the current simulation are kept. The width, the height and **Energy** start with the values of the current simulation, and **Adopt parameters** keeps its last setting, which is on at first. **OK** replaces the current simulation without saving it. The new world contains no matter and no creatures, so it is not a good place to start, see [Getting started](getting-started.md).
- **Save picture** renders the current view as a PNG file with the width and height you enter. The picture can be much larger than the screen, but the graphics card limits its maximum size.
- **Mass operations** (Alt+H) randomizes properties such as energy, age or color of many objects at once.
- **Image converter** (Alt+Y) turns an image file into a pattern of solid objects.
- **Display settings** sets full screen mode, resolution, frame rate and the scaling of the user interface.
- **Network settings** sets the server address. **Count me as active** decides whether ALIEN is counted among the active simulators shown in the **Browser**.

## Console mode

**View > Console mode** (Alt+C) hides the user interface and switches off the rendering, so that a running simulation gets the full power of the graphics card. This is useful for long runs. **Slow down** and **Sync with rendering** are switched off until you return. A paused simulation stays paused, so start it before you switch. The console window shows the time step, the time steps per second and the numbers of cells, creatures and lineages. If the [MCP server](ai-agents.md) is running, AI agents can continue to work, and the console window lists their commands. Press **Esc** to return to the user interface. Press **Q** or **Ctrl+C** to quit ALIEN, which saves the simulation if **Save on exit** is switched on. Console mode is not available while a video is recorded.
