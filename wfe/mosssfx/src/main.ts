/** Boot: the kit builds the patch function, polls the server and keeps the tree in sync (a sound model has no saved voices). */
import { boot } from "../../kit/boot.js";
import { App } from "./components/App.js";
import { page } from "./state.js";

boot(page, App, false);
