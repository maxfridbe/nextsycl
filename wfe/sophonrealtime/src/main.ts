/** Boot: the kit builds the patch function, polls the server and reads the saved voices (a cloned voice is one of them). */
import { boot } from "../../kit/boot.js";
import { App } from "./components/App.js";
import { page } from "./state.js";

boot(page, App);
