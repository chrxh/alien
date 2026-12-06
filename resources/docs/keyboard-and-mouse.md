# Keyboard and mouse

This chapter lists the keyboard shortcuts and the main mouse actions. The menus also show the shortcuts next to their entries. The few controls you need to watch a world are introduced in [Watch a living world](watch-a-world.md).

The mouse works in two modes. In navigation mode, the mouse only zooms and moves the view, and a click selects nothing. In edit mode, the left and right mouse buttons use the tool chosen in the tool bar, for example to select, draw or push objects. **Alt+E** or the round button in the lower left corner switches between the two modes, and ALIEN keeps the chosen mode for the next start. See [Edit mode](user-interface.md#edit-mode).

Shortcuts do not work while a text field has the keyboard focus or while a dialog is open.

## Mouse

The mouse acts on the world only where no window covers it.

| Action | Navigation mode | Edit mode |
| --- | --- | --- |
| Mouse wheel | Zoom | Zoom |
| Middle mouse button and drag | Move the view | Move the view |
| Left mouse button | Hold to zoom in | Use the selected tool, for example to select, draw or push objects |
| Right mouse button | Hold to zoom out | With the **Select and move** tool: drag a selection rectangle. With the line, curve and polygon tools: remove the last point |
| Ctrl and left click | | With the **Select and move** tool: add the objects under the cursor to the selection or remove them |
| Drag the round handle above the selection frame | | Rotate the selection |
| Hold Shift | | Switch temporarily between editing only the selected objects (**Apply to selected objects**) and editing them together with all objects connected to them (**Apply to entire networks**). This affects edits such as moving, rotating, copying and deleting. |
| Drag the selection while the simulation runs | | Move the selected objects together with all objects connected to them, even with **Apply to selected objects** or **Shift**. Releasing the mouse button while still moving the mouse throws them. |

Zooming keeps the point under the mouse cursor in place. Without a middle mouse button, for example on a touchpad, drag the scrollbars at the right and bottom edges of the screen to move the view.

Some windows have mouse and keyboard actions of their own, for example:

- Hold **Ctrl** and click a slider to type in a precise value.
- While the **Simulation parameters** window has the focus, start typing to filter the parameters by name.
- Double-click an entry in the **Browser** to open it. In the gallery, the arrow keys also select an entry and **Enter** opens it. An entry of the server is downloaded first. A simulation replaces the current one without asking.
- Hold **Ctrl** and click rows in the lineage table of the **Statistics** window to select several lineages.
- In the preview of the genome editor, turn the mouse wheel to zoom and drag with the middle mouse button to move the view.

## General

| Shortcut | Function |
| --- | --- |
| F1 | Open or close the documentation |
| F7 | Switch between window mode and full screen at the desktop resolution |
| Space | Run or pause the simulation |
| Ctrl+N | Open the **New simulation** dialog, which creates an empty world in place of the current one |
| Ctrl+O | Open a simulation file from any folder |
| Ctrl+S | Open the **Save simulation** dialog |

## Windows

Each shortcut opens its window, or closes it if it is already open. The windows are described in [The user interface](user-interface.md#windows).

| Shortcut | Window |
| --- | --- |
| Alt+1 | Temporal control |
| Alt+2 | Spatial control |
| Alt+3 | Statistics |
| Alt+4 | Simulation parameters |
| Alt+5 | MCP server |
| Alt+6 | Log |
| Alt+W | Genome editor |
| Alt+B | Browser |

## Editing

Apart from **Alt+E**, these shortcuts work only in edit mode. The tools are explained in [Sandbox and editing](sandbox.md) and the inspection windows in [The user interface](user-interface.md#inspection-windows).

| Shortcut | Function |
| --- | --- |
| Alt+E | Switch the edit mode on or off |
| Alt+N | Inspect the selected objects |
| Alt+F | Open the genomes of the selected creatures in the genome editor |
| Alt+P | Inspect the selected creatures |
| Alt+S | Inspect the selected [spawning points](energy.md#spawning-points) |
| Esc | Close all inspection windows or, if none is open, clear the selection. A line, curve or polygon that is being drawn is also aborted. |
| Ctrl+C | Copy the selection |
| Ctrl+V | Paste |
| Del | Delete the selection |
| Enter | Finish a line, curve or polygon |

## View and tools

| Shortcut | Function |
| --- | --- |
| Alt+O | Show or hide the cell info overlay, which labels each cell with its cell type when you zoom in far enough |
| Alt+X | Show or hide the message overlay |
| Alt+U | Show or hide the user interface. While it is hidden, all windows and the menu bar are invisible, including this documentation. Press **Alt+U** again to bring them back. |
| Alt+I | Show or hide the simulation. While it is hidden, the screen shows *Rendering disabled*, and a running simulation keeps running. |
| Alt+C | Console mode, not available while a video is recorded. In the console, press **Esc** to return to the user interface. Press **Q** or **Ctrl+C** to quit ALIEN. See [Console mode](user-interface.md#console-mode). |
| Alt+H | Mass operations |
| Alt+Y | Image converter |
| Alt+V | Recorder |

> **Note:** If all windows or the whole world suddenly disappear, a shortcut may have hidden them. Press **Alt+U** to show the user interface again and **Alt+I** to show the simulation again. In console mode, press **Esc** to return to the user interface.

## Network

These shortcuts concern the ALIEN server. Browsing and downloading need no account. **Alt+D** and **Alt+Q** work only while you are logged in. See [Sharing in the browser](files.md#sharing-in-the-browser).

| Shortcut | Function |
| --- | --- |
| Alt+L | Open the **Login or register** dialog to log in or to create an account |
| Alt+D | Open the **Save simulation** dialog with *Community* preselected, to share the current simulation with everyone |
| Alt+Q | Open the **Save genome** dialog with *Community* preselected, to share the genome of the genome editor with everyone |
