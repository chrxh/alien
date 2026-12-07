# Troubleshooting

Solutions for the most common problems. Terms such as flashback or head cell are explained in the [Glossary](glossary.md). If your problem is not listed, ask on the [Discord server](https://discord.gg/7bjyZdXXQ2) or open an issue on [GitHub](https://github.com/chrxh/alien/issues).

## ALIEN does not start or crashes

Please make sure that:

1. You have a supported graphics card. For NVIDIA, this is a GPU with compute capability 7.5 or higher, for example from the GeForce GTX 16 series, the RTX 20 series or newer. For AMD, it is a GPU of the RDNA2 generation or newer, for example from the Radeon RX 6000 series. Support for AMD GPUs is experimental, so ALIEN may run slowly or crash on them. On Windows, *alien.exe* is for NVIDIA and *alien-amd.exe* for AMD.
2. The latest graphics driver is installed.
3. The installation folder and its parent folders contain no non-English characters. On Windows, the user name should not contain such characters either.
4. ALIEN has write access to its own folder.
5. ALIEN is started from its own folder, for example with the Start menu entry or with a double click on the program file. Otherwise it does not find its *resources* folder and closes right away.
6. With several graphics cards, the primary monitor is connected to the card that ALIEN uses. ALIEN computes on a dedicated card and prefers the one with the highest compute capability. It also renders on this card if the card can show the window, which is the case when the primary monitor is connected to it. Otherwise ALIEN renders on another card, which slows it down.
7. On computers with integrated and dedicated graphics, ALIEN runs on the dedicated card. On Windows, you can set this in the *Graphics settings* by adding *alien.exe*, or *alien-amd.exe* for an AMD card, and choosing *High performance*.

If the problem persists, enable **Settings > Debug mode**, reproduce the problem and attach *log.txt* and *trace.txt* from the ALIEN folder to a GitHub issue. ALIEN replaces *log.txt* at every start, so copy the file before you start ALIEN again.

ALIEN switches **Debug mode** off again at the next start. If ALIEN crashes before you can use the menu, start it with the option -d to switch on debug mode from the beginning. To do this, open a command prompt in the ALIEN folder and enter `alien.exe -d`, or `alien-amd.exe -d` for AMD.

## Nothing moves

- Every simulation opens paused: at the first start, at every later start and whenever a simulation is created, opened or downloaded. Press **Space** or choose **Simulation > Run** to run it. Press **Space** again to pause it.
- While the simulation is paused, **Time steps per second** in the **Temporal control** window usually shows 0.
- **Space** and the other shortcuts do not work while a text field is active, for example the filter field of the **Browser**, or while a dialog is open. Click outside the text field or close the dialog first.

## The simulation is slow

- Large worlds with many objects need a powerful graphics card. Try a simulation with fewer objects. For a simulation on the server, the right column of the **Browser** shows the number of **Objects**.
- Rendering also uses the graphics card. Lower the **Frames per second** in **Settings > Display settings**, hide the simulation with **Alt+I**, or switch to [console mode](user-interface.md#console-mode) with **Alt+C**.
- Check that **Slow down** and **Sync with rendering** in the **Temporal control** window are switched off.
- An exploding population fills the world with cells and slows the simulation down. See [Energy](energy.md#troubleshooting-energy).

## The user interface is too small or too large

Open **Settings > Display settings**. **Adopt scaling from OS** is enabled by default and takes the scaling from the operating system. To set the scaling yourself, disable it and change **Content scaling**, which ranges from 1 to 4. Then click **Adopt** and confirm with **Yes**. ALIEN saves the setting and closes, and the new scaling applies when you start ALIEN again.

## The original parameters cannot be restored

- In the **Simulation parameters** window, the revert button next to a parameter restores its reference value. Usually this is the value that the parameter had when the simulation was opened. **Open parameters**, **Paste parameters**, resizing the world and **Mass operations** without **Restrict to selection** make the current values the new reference values. See [The parameter window](simulation-parameters.md#the-parameter-window).
- **Settings > Save on exit** is on by default. When ALIEN closes, it saves the simulation with all changed parameters. The next start continues with them as the new reference values, so the revert buttons can no longer bring back the original values.
- **Load flashback** keeps the changed parameters, except the **External energy amount** and the positions of moving layers and radiation sources.
- To get the original values back, open the simulation again, for example from **Featured** in the **Browser**. This also restores its objects and replaces the current simulation, so save that first with **Ctrl+S** if you want to keep it.

## My creatures do not move

- Muscles need a signal. Switch to edit mode with **Alt+E**, select the muscle cells and press **Alt+N**. In the inspection window, open **Neural activity** and check that **Signal #0** is not 0.
- Signals flow from the last node of a gene towards node 0. A sensor or other signal source belongs at the end of the gene.
- Muscles in *Auto bending* mode need a signal in channel #0 that stays either positive or negative. A negative value reverses the thrust, so a square signal that alternates between positive and negative values hardly moves a creature. Channel #1 gives the desired direction, and muscles that would push away from it reduce or stop their work. See [Muscle](cell-types.md#muscle).
- Sensors, muscles and communicators need the front direction of their creature. The head cell sends it out every 100 time steps, so newly built cells can stay idle for up to about 100 time steps.
- Cells under construction are inactive. They become active when the last node of their gene is built. With several concatenations or branches, each copy of the gene becomes active as soon as its own last node is built. Body parts that a creature builds later with its own constructors stay inactive until they are complete, while the rest of the creature already acts.

## My seeds do not build anything

- A seed created with **Create seed** in the genome editor has only the normal energy of a cell and needs more energy before it can build. Use **Create seed with energy**, or fill the external energy pool and make sure that **Inflow for constructors** is greater than zero.
- **Inflow threshold factor** should be 0, which is the default. With a higher value, a seed requests energy from the pool only after it has gathered this fraction of the required energy by itself, for example from energy particles.
- Constructors without an **Auto trigger interval** wait for a signal in channel #0.
- A construction is postponed if the new connection would cross other connections nearby, for example when the seed sits inside dense matter. Move the seed to a free spot.

## The population explodes or dies out

See [Energy](energy.md#troubleshooting-energy) and [Evolution experiments](evolution.md#ingredient-3-selection).

## The Browser stays empty

If ALIEN cannot reach the ALIEN server, the workspaces of the server stay empty, and **Refresh** reports *Failed to retrieve browser data*. At the first start, ALIEN also downloads its welcome scene from the server. Without a connection, it reports *The simulation could not be loaded* and creates an empty world instead.

- Check your internet connection.
- Check the **Server address** in **Settings > Network settings**. By default, it is *api.alien-project.org*.
- Click **Refresh** in the tool bar of the **Browser**.
- As soon as the **Browser** shows simulations, double-click one in **Featured** to replace the empty world.

## My AI agent cannot connect

- In the **MCP server** window (Alt+5), check that the status is *Running*.
- The agent must connect to ALIEN from the same computer. Chat applications that connect through their provider's servers on the internet cannot reach ALIEN.
- An agent inside WSL on Windows cannot reach ALIEN in the default network mode of WSL. Start the agent in Windows itself, or switch WSL to mirrored networking, which needs Windows 11 22H2 or newer. To switch, open the file *.wslconfig* in your Windows user folder, or create it, and add the line *networkingMode=mirrored* below the line *[wsl2]*. Then enter `wsl --shutdown` in a Windows terminal and start WSL again.
- The URL configured in the agent must match the one shown in the **MCP server** window, including the port.
- If another program uses the port, choose a different port with the **Settings** button of the **MCP server** window, click **Start server** again and update the URL in the agent. In Claude Code, remove the old entry with `claude mcp remove --scope user alien` and add ALIEN again as described in [Connecting an agent](ai-agents.md#connecting-an-agent), with the new port in the URL.
- *alien-cli* only runs an MCP server if it has been started with --mcp. The option --mcp-port chooses a different port.
- Some agents need to be restarted after adding a new MCP server.

## My simulation is lost

- Opening a simulation replaces the current one at once, without asking and without saving it. This applies to a double-click in the **Browser**, to **Simulation > New** and **Simulation > Open** and to simulations that an AI agent creates, loads or downloads. **Load flashback** cannot bring the previous simulation back, because ALIEN replaces the flashback whenever a simulation is created or opened. Save your simulation with **Ctrl+S** before you open another one. Saved simulations are listed in **My simulations** in the **Browser**.
- If **Settings > Save on exit** is enabled, which is the default, ALIEN saves the simulation when you close the program normally and opens it again at the next start. After a crash there is no such save, so ALIEN opens the simulation of the last normal exit instead.
- **Autosaves** in the left column of the **Browser** shows the autosaves. Autosaves exist only if you created them with **Autosave now** or switched on automatic saving with **Activate autosave** above the autosaves. Automatic saving is off after every start of ALIEN and after a simulation has been created or opened. Save points of earlier versions appear there as well if their folder lies in the folder of the simulations of this computer.
- The flashback of the **Temporal control** window exists only in memory and is lost when ALIEN is closed. See [Running the simulation](user-interface.md#running-the-simulation).

## The documentation is missing

- **F1** or **Help > Documentation** opens and closes the documentation window. If the window is hidden behind another window, for example behind the **Browser**, the first press of **F1** closes it and the second press brings it back in front. A click on a visible part of the window also brings it to the front.
- **Alt+B** closes the **Browser** if it covers the documentation.
- If all windows and the menu bar have disappeared, press **Alt+U** to show them again.
- The switch **Show after startup** at the bottom of the documentation window decides whether the documentation opens at the next start. Closing the window does not change it.
- If the documentation window shows *No documentation found*, the folder *resources/docs* with the file *contents.md* is missing. ALIEN looks for it first in the folder from which it was started and then in the folder of the program file. Install ALIEN again to restore it.
