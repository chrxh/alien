# Sandbox and editing

ALIEN can also be used as a physics sandbox. You can push, throw and cut the matter of a world, draw new rocks and liquids and watch how everything reacts. This chapter introduces the materials of the world, the editing tools and the parameters that control the physics. No knowledge of creatures is needed.

![Glowing fluids rising from vents](images/sandbox.jpg)

Pushing, throwing, cutting, selecting and inspecting work in every running world, for example in the Featured worlds of the **Browser**. Try them in the world that is open, such as *Evolution/Presets/Hanging Garden/Base* from [Getting started](getting-started.md). You can also draw new matter into it. The Featured world on the server stays unchanged, and opening it again from the **Browser** brings back its original state.

Drawing a whole world from nothing comes later, because a living world needs creatures, an energy supply and parameters that work together.

> **Note:** Edits cannot be undone with **Ctrl+Z**. ALIEN creates a flashback when a world is opened. **Load flashback** in the **Temporal control** window (**Alt+1**) brings all objects and the time step back to that moment. Before a larger experiment, click **Create flashback**. It replaces the flashback with the current state.
>
> Opening another world replaces the current one without asking. To keep your changes, save the world first with **Ctrl+S**, see [Keep or discard changes](play-with-parameters.md#keep-or-discard-changes).

## Materials

Matter in the world consists of small round particles called **objects**. There are five kinds of objects, plus energy particles:

| Material | Description |
| --- | --- |
| **Elastic solid** | Particles that are connected to each other and form elastic bodies such as rocks, walls or machines. Connections break when the force becomes too large. |
| **Rigid solid** | Like an elastic solid, but the connected particles form a body that never deforms or breaks, for example a gear, see [Rigid bodies](#rigid-bodies). |
| **Fluid** | Particles without connections that flow like a liquid or a gas. Fluids can glow. |
| **Free cell** | Organic matter without a genome. Free cells serve as food for creatures and decay when their energy is too low. |
| **Cell** | The building block of creatures. Cells have a genome, a small neural network and a cell type. They are not drawn by hand but grow from genomes. To add creatures, see [Place a ready-made creature](change-a-creature.md#place-a-ready-made-creature). |
| **Energy particle** | Free energy that drifts through the world. Cells and free cells absorb energy particles on contact, but solids and fluids do not. |

Elastic solids and rigid solids are both called **solids**. They block the view of sensor cells.

Objects can be linked by **connections**, elastic bonds that break when they are stretched too far or when too much force acts on an object, see [Basic physics](#basic-physics). An object can have up to six connections. Objects that are connected, directly or through other objects, form a **network**, for example a rock or a creature. Many editing tools act on whole networks.

Every object has a few basic properties:

- **Color.** One of ten customization colors. Many simulation parameters can be set per color, so the color also affects how an object behaves. For example, elastic solids of one color can be made more fragile than those of another color.
- **Energy.** The energy of an object also determines its brightness.
- **Stiffness.** How strongly the object resists the deformation of its connections.
- **Static.** Static objects are not affected by forces, never age and never decay. They keep their current velocity, so they stay in place only if their velocity is zero. Use them for walls and anchors.
- **Sticky.** Sticky objects form new connections when they collide with other objects. It is enough if one of the two objects is sticky. The collision must be at least as fast as the **Fusion velocity** parameter, and both objects must have fewer than six connections. Fluids and static objects never connect this way, and rigid solids do not connect to each other.

## Entering edit mode

Press **Alt+E** or click the round button in the lower left corner. A tool bar appears next to the button. Its tools are shown as icons. Hover the mouse over an icon to see its name. Most tools show a small card above the tool bar with their options and a hint on how to use them. Press **Alt+E** again to return to navigation mode.

In edit mode, the left and right mouse buttons use the chosen tool and no longer zoom. The mouse wheel still zooms, and the middle mouse button still moves the view. ALIEN keeps the edit mode and the chosen tool for the next start.

## Creating matter

Choose one of the creation tools in the tool bar:

| Tool | How to use it |
| --- | --- |
| **Draw freehand** | Hold the left mouse button and paint. The **Pencil radius** sets the width of the stroke. |
| **Single object** | Left click to place one object or energy particle. |
| **Rectangular object network** | Left click to place a rectangle of connected objects. |
| **Hexagonal object network** | Left click to place a hexagon made of rings around the center. **Layers** sets the number of rings, counting the center object as the first. |
| **Disc-shaped object network** | Left click to place a disc. An **Inner radius** greater than 0, such as the default of 5, creates a ring. |
| **Object network along a line** | Left click to add points, right click to remove the last point, **Enter** to finish, **Esc** to abort. |
| **Object network along a Bezier curve** | Like the line tool, but the points define a smooth curve. |
| **Polygon-shaped object network** | Like the line tool, but the points define the outline of a filled polygon. |

The option card of each tool sets the **Color**, the **Material** and the **Energy** of the new objects. Depending on the tool and the material, it also shows further settings: the size of the shape, the **Object distance** between neighboring objects, the **Stiffness** of elastic solids and free cells, the **Glow** of fluids and the **Sticky** and **Static** checkboxes. With *Energy particles* as the material, the tools create free energy instead of matter.

Gravity comes from layers, so whether new objects fall depends on the world, see [Basic physics](#basic-physics). Building is easier while the simulation is paused, because nothing moves until you press **Space**.

> **Tip:** The **Image converter** (**Alt+Y** or the **Pattern from image** button) turns an image file into a pattern of connected elastic solids. Every pixel that is not almost black becomes one object, in the customization color that best matches its hue and saturation. The objects lie one unit apart, so an image of 300 x 200 pixels gives a pattern of about 300 x 200 units with up to 60,000 objects. Use a small image, because a photo with millions of pixels creates millions of objects. The pattern appears in the middle of the view and is selected. This is a quick way to bring logos or drawings into a world.

## Rigid bodies

Connected **rigid solids** move as one body. The body collides with other rigid bodies, elastic solids, free cells and cells at its surface, so gears can drive each other with their teeth or pull an elastic belt. Fluids act on it with their pressure, so a wheel with blades can scoop them up. The **Static** property of its particles determines how it moves:

- **No static particle.** The body moves and rotates freely.
- **One static particle.** This particle is the axle. The body only rotates around it.
- **Several static particles.** The body keeps its velocity and its rotation whatever it touches. Use it as a motor or, without velocity, as a fixed part.

Rigid solids with much energy shine and light their surroundings when **Ray tracing** is active.

## Selecting and moving

With the **Select and move** tool:

- **Click** an object to select it. A click selects all objects close to the mouse cursor, so zoom in far to select a single object. Hold **Ctrl** while clicking to add objects to the selection or to remove them.
- **Drag with the right mouse button** to select all objects inside a rectangle.
- **Drag with the left mouse button** to move the selection. If the simulation is running, the selection follows the mouse and keeps its momentum when you release it, so you can throw objects.
- **Drag the round handle** above the selection frame to rotate the selection.
- Press **Esc** to deselect.

Three buttons at the right end of the tool bar change how edits work:

- **Apply to entire networks** makes most edits, such as moving, rotating, coloring, copying and deleting, affect the complete networks that the selected objects belong to. This is the default. Deleting a single object of a rock then removes the whole rock.
- **Apply to selected objects** makes these edits affect only the selected objects. When they are moved, their connections to unselected objects may break.
- **Glue on contact** connects moved or rotated objects to the objects they touch when it is switched on.

Holding **Shift** temporarily switches between the first two. While the simulation is running, dragging always moves the entire networks of the selected objects and ignores **Glue on contact**. The dragged objects pass through other objects until you release them.

## The action bar of a selection

When the **Select and move** tool is active, a small action bar appears above the selection:

- **Color**, **Stickiness** and **Static** change these properties for all selected objects.
- **Make uniform velocities** gives all selected objects the same velocity, so that they move as one block.
- **Release stresses** makes the current shape of the selection its new resting shape. A bent or squeezed structure then keeps its form instead of springing back.
- **Glue selection** connects neighboring objects inside the selection.
- **Multiply** creates copies of the selection, either in a grid or at random positions in the whole world. It always copies the entire networks, even with **Apply to selected objects**.
- **Copy** (**Ctrl+C**) copies the selected objects and **Delete** (**Del**) removes them. **Paste** (**Ctrl+V** or the **Paste** button in the tool bar) inserts the copy in the middle of the view and selects it, so you can drag it into place.
- **Inspect** opens inspection windows for the selected objects or creatures, or opens the genomes of the selected creatures in the genome editor.
- **Transform** sets position, velocity, rotation angle and angular velocity numerically.

## Cutting and pushing

- **Scissors: cut connections.** Hold the left mouse button and drag across connections to cut them. With **Only in selection**, only connections between selected objects are cut.
- **Apply forces.** Hold the left mouse button and drag to push everything under the cursor in the direction of the movement. This tool works only while the simulation is running.

## Inspecting and changing individual objects

Zoom in far, click an object and press **Alt+N**, or click **Inspect** in the action bar and choose **Objects (ALT+N)**. An inspection window opens for each object under the click, but not for the objects connected to it. At most 20 inspection windows can be open at the same time. If a selection would exceed this limit, for example after a selection rectangle, no window opens and a message appears instead. The window shows the properties of the object and lets you change most of them, for example its position, velocity, energy, color and whether it is static or sticky. For cells, you can also change the cell type and the neural network. The connections, the object id and the creature id are only displayed. **Esc** closes all inspection windows.

## Mass operations

**Tools > Mass operations** (**Alt+H**) changes many objects at once. It can randomize the colors of objects and genomes, choosing among the checked colors. It can also randomize energies, ages, the countdowns of detonator cells and the glow of fluids within chosen ranges. Further options give the creatures new random lineage ids and set the mutation rates of the genomes to fixed values. Each creature and each connected network gets its own random value. This is useful for creating variation between them, for example different shades among separate rocks or different colors in a population. With **Restrict to selection**, only the selected objects and the networks and creatures they belong to are changed.

## Basic physics

A few simulation parameters determine how matter behaves. They are set in the **Simulation parameters** window (**Alt+4**), and a change takes effect at once, even while the simulation runs. [Change the motion](play-with-parameters.md#change-the-motion) has guided experiments with friction, gravity and wind, and [Simulation parameters](simulation-parameters.md) describes every parameter.

**Load flashback** keeps most parameter changes, but the revert button next to each parameter undoes them, see [Before you change anything](play-with-parameters.md#before-you-change-anything).

These parameters shape the behavior of matter:

- **Friction** slows down the motion of objects, but not of energy particles. Without friction, objects keep moving forever.
- **Maximum force** and **Maximum distance** decide when connections break. If the force on an object exceeds the maximum force, the object loses all its connections with a certain probability per time step. A connection that is stretched beyond the maximum distance breaks. Low values make elastic solids fragile.
- **Rigidity of solids** makes connected elastic solids move more like rigid bodies.
- **Pressure**, **Viscosity** and **Smoothing length** control how neighboring objects push each other apart and even out their velocities. They shape the flow of fluids, but they also act when elastic solids, free cells and cells collide.
- There is no gravity parameter. Gravity, wind and currents come from **layers**, areas of the world with parameters of their own. A layer with a *Linear* force field pushes the objects and energy particles in its area in one direction, but not static objects. *Evolution/Presets/Hanging Garden/Base* creates its gravity this way.

In a world without gravity, you can add it yourself:

1. In the **Overview** of the **Simulation parameters** window, select the last entry. Click **Add parameter layer** in the tool bar. The new layer appears at the end of the list and as a tinted circle near the middle of the world.
2. In the *Shape* group of the new layer, click the arrow buttons of **Shape** until it shows *Rectangular*. Drag both sliders of **Core size (width,height)** to their right end. The layer and its tint now cover the whole world.
3. In the *Force field* group, tick the checkbox in front of **Field type**. Click its arrow buttons until it shows *Linear*.
4. Drag the **Angle** slider to its right end. At 180, the force points down. At 0, the default, it points up, and at 90 to the right.

Let the world run and watch whether loose objects start to sink. **Strength** sets how strong the pull is. The world has no edges, so objects that fall out at the bottom come back at the top, unless a static floor stops them.

Force fields do not add up. Where layers overlap, the later layer in the **Overview** wins, so the new layer replaces the force fields of all other layers. To remove it, select it and click **Delete selected layer/radiation source**. The revert buttons cannot remove a layer.

The next chapter, [Your first creature](first-creature.md), builds a creature from nothing in an empty world. It works best after the chapters of **Start here**. If you have not finished them yet, continue with [Play with parameters](play-with-parameters.md) first. An AI agent can also build larger scenes from a description, see [Work with AI agents](ai-agents.md).
