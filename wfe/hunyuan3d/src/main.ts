/** Boot: the 3D kit builds the patch function, polls the server and keeps the tree in sync. */
import { boot } from "../../kit3d/boot.js";
import { App } from "./components/App.js";
import { page } from "./state.js";

boot(page, App);
