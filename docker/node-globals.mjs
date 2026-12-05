// Node in TaskGenie's image: a bare `import "pkg"` that finds no such package
// in the project falls back to the globally installed ones (TypeScript,
// @playwright/test, EXTRA_NPM) -- as `require` does through NODE_PATH, which
// `import` ignores. A project's own node_modules still come first: this only
// answers when nothing else did. Loaded into every node process through
// NODE_OPTIONS (see the Dockerfile). A Node without module.registerHooks
// (before 22.15 / 23.5: one from EXTRA_APT, say) just doesn't get it --
// a named import of it would stop every node process from starting.
import * as nodeModule from "node:module";

// Resolved as if imported from here (/usr/local/lib): the lookup then finds
// /usr/local/lib/node_modules, where `npm install -g` puts packages.
const GLOBALS = import.meta.url;
// A specifier that names a package: not "./x", "/x", "file:..." or "node:...".
const PACKAGE = /^(?![./]|[a-zA-Z][a-zA-Z0-9+.-]*:)/;

nodeModule.registerHooks?.({
  resolve(specifier, context, nextResolve) {
    try {
      return nextResolve(specifier, context);
    } catch (error) {
      const missing =
        error?.code === "ERR_MODULE_NOT_FOUND" || error?.code === "MODULE_NOT_FOUND";
      if (!missing || !PACKAGE.test(specifier) || context.parentURL === GLOBALS) {
        throw error;
      }
      try {
        return nextResolve(specifier, { ...context, parentURL: GLOBALS });
      } catch {
        throw error; // not installed globally either: the project's error
      }
    }
  },
});
