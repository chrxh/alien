// The files of the user are kept in the storage of the browser, all other files are part of the program and are loaded with the page.
// A changed file is saved by aligning the storage with the files of the page. This requires that the page has loaded all stored files and
// that no other page changes them.
Module["preRun"] = [].concat(Module["preRun"] ?? [], () => {
    const mounts = [];
    // The storage has to finish its work after the end of the program
    IDBFS.quit = () => {};
    Module["isStorageBusy"] = () => mounts.some((mount) => mount.idbPersistState && mount.idbPersistState !== "disabled");
    for (const directory of ["/alien/settings", "/alien/simulations", "/alien/resources/autosave"]) {
        FS.mkdirTree(directory);
        const { mount } = FS.mount(IDBFS, { autoPersist: true }, directory);
        mount.idbPersistState = "disabled";
        mounts.push(mount);
    }
    ENV["XDG_CONFIG_HOME"] = "/alien/settings";

    const synchronize = IDBFS.syncfs;
    IDBFS.syncfs = (mount, populate, callback) => synchronize(mount, populate, (error) => {
        if (error) {
            console.warn(error);
            Module["showNotice"]?.(populate ? "The files in the storage of the browser could not be loaded. New files are not stored there, download them to keep them."
                                            : "The files could not be saved in the storage of the browser. Download your simulation to keep it.");
        }
        callback(error);
    });

    addRunDependency("storage");
    const load = () => FS.syncfs(true, (error) => {
        if (!error) {
            mounts.forEach((mount) => mount.idbPersistState = 0);
        }
        FS.chdir("/alien");
        removeRunDependency("storage");
    });

    // Only for a program that has ended
    const closeStorage = () => {
        IDBFS.syncfs = (mount, populate, callback) => callback(null);
        IDBFS.dbs.forEach((database) => database.close());
        IDBFS.dbs.clear();
    };

    // A reloaded page waits until the previous one has released the lock
    const lockUntilPageIsClosed = () => { Module["closeStorage"] = closeStorage; load(); return new Promise(() => {}); };
    Module["requestStorageConsent"]().then(() => {
        navigator.locks.request("alien-storage", { signal: AbortSignal.timeout(3000) }, lockUntilPageIsClosed)
            .catch(() => Module["showMessage"]?.("ALIEN is already running in another tab or window of this browser."));
    });
});
