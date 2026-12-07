# Work with AI agents

An AI agent can operate ALIEN for you. You describe in plain language what you want, and the agent carries it out while you watch. It can explain what happens in a world, change simulation parameters, run experiments, read statistics and look at the result through screenshots. Agents are especially useful for complex designs, such as new creatures or whole worlds, that would take long to build by hand.

For example, you can write:

- "Create a mysterious deep-sea scene with glowing jellyfish-like creatures."
- "My population dies out after a while. Check the energy balance and suggest better parameters."

Agents work best after [Watch a living world](watch-a-world.md) and [Play with parameters](play-with-parameters.md), because you can then describe precisely what you want and judge the result. The command log of ALIEN lists every command of the agent, so you can follow its work and learn from it.

## What you need

ALIEN does not contain an AI model itself. It contains a built-in **MCP server**, to which you connect an agent of your choice. MCP, the Model Context Protocol, is an open standard that lets AI agents use other programs.

If you have never used an AI agent, try Claude Code. It runs in a terminal and needs a paid account with Anthropic. Its installation is described at [claude.com/claude-code](https://claude.com/claude-code). Claude Code meets the conditions below, so you can skip them and continue with [Connecting an agent](#connecting-an-agent). If you run it inside WSL on Windows, see [My AI agent cannot connect](troubleshooting.md#my-ai-agent-cannot-connect) first.

Any other agent or MCP client works as well, regardless of the AI provider, if it meets these two conditions:

- It runs on the same computer as ALIEN. The MCP server only accepts connections from this computer. An agent inside WSL on Windows needs a change to the network settings of WSL, see [My AI agent cannot connect](troubleshooting.md#my-ai-agent-cannot-connect).
- It supports MCP servers of type *HTTP*, which some agents call *Streamable HTTP*. The older type *SSE* does not work.

> **Note:** An AI chat in a web browser cannot reach ALIEN, because the chat runs on the servers of its provider. The same applies to chat apps that connect to MCP servers through the internet.

This chapter is optional. If you do not want to set up an agent now, continue with [How life works](how-life-works.md). To create pictures and videos first, continue with [Generative art](generative-art.md) instead.

## Connecting an agent

1. Open **Windows > MCP server** (**Alt+5**). The button with the agent icon in the edit mode tool bar also opens this window.
2. Click **Start server**. The status changes to *Running*. ALIEN remembers this and starts the server automatically next time.
3. In your AI agent, add an MCP server of type *HTTP*, which some agents call *Streamable HTTP*. Use the URL shown in the window. By default it is `http://127.0.0.1:8765/mcp`. The **Copy** button copies it to the clipboard.

   With Claude Code, open a terminal, for example Windows Terminal on Windows. Type the following command and press **Enter**:

   ```
   claude mcp add --scope user --transport http alien http://127.0.0.1:8765/mcp
   ```

   The option --scope user makes ALIEN available wherever you start Claude Code. Then type `claude` and press **Enter** to start Claude Code, and ask the question of step 4 there. If the agent asks for permission to use the tools of ALIEN, allow it.

4. Check the connection. Ask the agent "How large is the world in ALIEN, and is the simulation running?" The commands of the agent then appear in the **Command log** below the URL. If nothing appears, see [My AI agent cannot connect](troubleshooting.md#my-ai-agent-cannot-connect).

> **Note:** If ALIEN reports that the port is not available, choose another one with the **Settings** button of the **MCP server** window, click **Start server** again and update the URL in your agent. In Claude Code, first remove the old entry with `claude mcp remove --scope user alien`, then run the command of step 3 again with the new port in the URL.

## First requests

Start with a world that you know from [Watch a living world](watch-a-world.md), for example *Evolution/Presets/Hanging Garden/Base*. Then you can judge whether the answers of the agent are right. Send these requests one after the other and watch the world in between:

1. "Describe the world that is open in ALIEN. What lives in it, and where does the energy come from?"
2. "Pick one creature, take a screenshot of it and explain how it moves and feeds."
3. "Create a flashback. Then raise the friction tenfold, run the simulation for 2,000 time steps and tell me what has changed."
4. "Reset the simulation parameters, then load the flashback."
5. "Design a small creature that can live in this world, place five of them and move the view to them."

Requests 3 and 4 show the safe way to try a change. The flashback restores the world and the time step, and the reset restores the simulation parameters.

[How life works](how-life-works.md) and [Change a creature](change-a-creature.md) explain how creatures are built, which helps to judge a design like the one of request 5.

The agent works on the world in the ALIEN window, so you can watch what it does. To check its work:

- **Command log.** The **MCP server** window lists the commands of the agent together with their results, the newest at the top. Hover over a command or a result to see more of it in a tooltip. The log keeps the latest 1000 commands.
- **Revert buttons.** In the **Simulation parameters** window (**Alt+4**), each parameter that the agent has changed shows an enabled revert button, as explained in [Before you change anything](play-with-parameters.md#before-you-change-anything). Enabled revert buttons also show your own changes that you have not reverted. The **External energy amount** changes by itself while the world runs, so its revert button can become enabled on its own.
- **Screenshots.** Ask the agent to take a screenshot after a change. It then sees the result itself and can compare it with your request.
- **Creatures.** To look at a creature that the agent has designed, open its genome as described in [Open the genome of a creature](change-a-creature.md#open-the-genome-of-a-creature). If it does not move, see [My creatures do not move](troubleshooting.md#my-creatures-do-not-move). Seeds that the agent places stay in the world and keep building creatures with the same genome as long as they get energy. A growing number of these creatures therefore does not show that the design reproduces by itself.
- **Flashback.** If you do not like a result, ask the agent to reset the simulation parameters. Then click **Load flashback** in the **Temporal control** window (**Alt+1**).

## Example prompts

You can phrase your requests as you would to a knowledgeable assistant. The following prompts show what is possible. The results are best when you describe precisely what you want to see. The first two groups work with the world that is open and are a good place to start.

> **Note:** Some prompts create a new world. ALIEN then replaces the current one without asking, so save it first with **Ctrl+S** if you want to keep it.

### Getting to know ALIEN

- "What is loaded in ALIEN right now? Describe the world and the creatures that live in it."
- "Find the most interesting creature, take a screenshot of it and explain how it is built."
- "Show me the genome of the selected creature and explain what each gene does."
- "Which lineages are the largest and how do they differ?"

### Changing parameters

These prompts explain and change the simulation parameters of the open world. You can undo the changes as shown in [First requests](#first-requests). Layers that the agent adds stay after a reset, so ask the agent to delete them.

- "Explain the simulation parameters of this world in simple terms. Which ones matter most?"
- "Create a flashback, double the attack strength and tell me how the ecosystem reacts."
- "Add gravity that pulls everything downwards, but only in the lower half of the world."
- "Paint a slowly drifting nebula into the background."

### Designing creatures

- "Design a small creature that swims towards energy particles and place five of them."
- "Build a plant that grows from a seed on the ground and forms a flower at its tip."
- "Create a predator with sensors, muscles and attacker cells that hunts the other creatures."

### Building worlds

- "Create a new world of 1000 x 600 with a rocky ground and a lake of glowing blue liquid."
- "Write the word ALIEN in large solid letters in the middle of the world and let them crumble."

### Evolution experiments

The last prompt sets up an experiment from scratch. Its result is easier to judge once you know the presets of [Evolution experiments](evolution.md).

- "Compare the genomes of the three largest lineages. What has evolved?"
- "My population dies out after a while. Check the energy balance and suggest better parameters."
- "Halve the neural network mutation rates of the largest lineage and leave its other evolved rates untouched."
- "Limit the sensor range of all predators to 40. Show me first which genomes would change."
- "Set up an evolution experiment with simple self-replicating creatures, an external energy supply and moderate mutation rates. Run it for 50,000 time steps and report how the population develops."

### Art and presentation

- "Find a beautiful view of the current simulation and take a screenshot of it."
- "Create a mysterious deep-sea scene with glowing jellyfish-like creatures."
- "Grow fractal trees with flowers on a dark background and arrange them nicely."

## Tips for working with agents

- **Save your work first.** The agent works on the simulation that is currently loaded in ALIEN. Save your simulation before you let the agent experiment, even if you want it to start a new world. When the agent creates, loads or downloads a simulation, ALIEN replaces the current one without asking.
- **Use flashbacks.** Ask the agent to create a flashback before larger changes. With **Load flashback** in the **Temporal control** window, you can then return to the saved world and time step. There is only one flashback, and a new one replaces the previous one. ALIEN also replaces the flashback with the resulting state whenever the agent creates, loads, downloads or resizes a world, or applies mass operations to the whole world.
- **Reset the parameters.** A flashback does not undo changes to the simulation parameters, apart from the **External energy amount** and the positions of moving layers and radiation sources. To undo them, ask the agent to reset the simulation parameters. This restores the same values as the revert buttons, usually the values that the world had when it was opened. After the agent creates, loads, downloads or resizes a world or applies mass operations to the whole world, a reset and the revert buttons only go back to the values at that moment. Creating a flashback does not change the values that a reset restores.

  Layers and radiation sources that the agent has added stay, so ask the agent to delete them. A reset cannot bring back layers or radiation sources that the agent has deleted. After the agent loads a parameter file, a reset and the revert buttons go back to the values of that file. To be safe, click **Copy parameters** in the **Simulation parameters** window before the agent starts. **Paste parameters** then restores the whole set, including deleted layers and radiation sources.

- **Work in steps.** Large tasks succeed more reliably when you split them into steps and check the result in between. Screenshots help the agent see what happened.
- **Leave the selection to the agent.** Do not click in the world in edit mode while the agent works. You and the agent share one selection, so its next command may act on the objects that you have selected.
- **Learn from the agent.** When the agent changes a simulation parameter, the command log shows the group and the name of the parameter, for example `Physics: Motion.Friction`. Type only the name, here *friction*, into the filter field of the **Simulation parameters** window to find it there. A `location` other than 0 in the command means a layer or radiation source, counted in the order of the **Overview** with **Base** as 0. Select that entry first, because the filter only searches the selected entry. You can also ask the agent where a setting is, so that you can change it yourself next time.
- **Let it read the documentation.** Through the MCP server, the agent can read this documentation, including a detailed reference of all cell types and parameters. If the agent seems unsure, ask it to read the relevant chapter first.
- **Avoid overloading ALIEN.** Every command runs inside ALIEN. Many requests in quick succession on a large world can make ALIEN respond slowly. If that happens, ask the agent to slow down or to work on a smaller world.
- **Stay in control.** Through ALIEN, an agent can save and load files, and download from the ALIEN server. If you are logged in, it can also upload the current simulation to **My uploads** on the server, visible only to you. Use the command log to check what it does, and stop the MCP server when you do not need it.

## Console mode and command line

For long runs without the user interface, the MCP server also works in console mode and in the command line interface:

- In [console mode](user-interface.md#console-mode), a running server stays available. The console window shows its address and lists the commands the agent sends.
- The [command line interface](files.md#command-line-interface) starts a server of its own with the option --mcp. Without an input file, it begins with an empty and paused world, which the agent can fill or replace. A simulation given with -i runs right away.

```
alien-cli --mcp
```

On Windows, enter the command in a terminal that is open in the ALIEN folder, as described in [Command line interface](files.md#command-line-interface). The agent has the same tools as in the graphical program. For screenshots, the graphics driver has to support Vulkan 1.3. If another program already uses port 8765, choose a different one with --mcp-port. When you stop *alien-cli*, the simulation is only saved if an output file has been given with -o.

The server only accepts connections from the same computer. To let an agent on your computer control *alien-cli* on another one, for example on a rented cloud server, forward the port with SSH. The URL stays the same:

```
ssh -L 8765:127.0.0.1:8765 user@server
```

## Available tools

The agent sees a description of every tool, so you do not need to know them. The table shows what an agent can do. It has no tools to record videos, to log in to the ALIEN server, to share simulations with the community or to change the settings in the **Settings** menu. Its screenshots show the world without the windows of ALIEN.

| Group | Tools |
| --- | --- |
| Temporal control | `get_time_info`, `run_simulation`, `pause_simulation`, `step_forward`, `step_backward`, `create_flashback`, `load_flashback`, `set_speed_limit` |
| Simulations and files | `create_simulation`, `resize_world`, `save_simulation`, `load_simulation`, `list_network_resources`, `download_network_resource`, `upload_simulation` |
| World editing | `create_object`, `create_rectangle`, `create_hexagon`, `create_disc`, `draw_freehand`, `create_line`, `create_curve`, `create_polygon`, `create_pattern_from_image`, `select_area`, `select_at`, `clear_selection`, `get_selection`, `delete_selection`, `fix_selection`, `color_selection`, `set_selection_sticky`, `move_selection`, `rotate_selection`, `relax_selection`, `glue_selection`, `connect_selection_to_surroundings`, `cut_connections`, `set_selection_velocity`, `set_selection_angular_velocity`, `uniform_selection_velocities`, `copy_selection`, `paste_selection`, `apply_force`, `multiply_selection_grid`, `multiply_selection_random`, `undo_multiplication`, `apply_mass_operations`, `get_genome`, `save_genome`, `create_seed`, `inject_genome`, `mass_edit_genomes`, `summarize_genomes` |
| Inspection and view | `get_simulation_info`, `get_statistics`, `set_view`, `take_screenshot`, `find_objects`, `inspect_objects`, `change_object`, `get_json_format` |
| Simulation parameters | `list_parameter_groups`, `get_parameters`, `set_parameters`, `enable_expert_settings`, `reset_parameters`, `list_locations`, `add_layer`, `add_radiation_source`, `clone_location`, `delete_location`, `move_location`, `load_parameters`, `save_parameters` |
| Documentation | `read_documentation` |

This completes **Start here**. The next chapter, [How life works](how-life-works.md), opens **Go further** and explains the ideas behind what you have watched. To create pictures and videos first, continue with [Generative art](generative-art.md).
