/** Boot: the kit builds the patch function and polls the server. Whisper has no sound history and no saved voices to read. */
import { boot } from "../../kit/boot.js";
import { App } from "./components/App.js";
import { page } from "./state.js";

boot(page, App, false);
