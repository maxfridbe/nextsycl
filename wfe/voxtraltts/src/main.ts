/** Boot: the kit builds the patch function, polls the server and keeps the tree in sync; then the door's enrolments. */
import { boot } from "../../kit/boot.js";
import { App } from "./components/App.js";
import { page, refreshEnroll } from "./state.js";

boot(page, App);
void refreshEnroll();
