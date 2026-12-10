/*! cos-serviceworker - Thomas Steiner, Apache-2.0 */
// SPDX-FileCopyrightText: 2026 Thomas Steiner
// SPDX-License-Identifier: Apache-2.0

/*
 * Includes code from coi-serviceworker
 * (https://github.com/gzuidhof/coi-serviceworker), whose license requires
 * this notice:
 *
 * Copyright (c) 2021 Guido Zuidhof
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// Adds a `Cross-Origin-Storage-Allow-Origin` header to this origin's responses
// through a service worker, for hosts that cannot set response headers, such
// as GitHub Pages. The same file runs as the page script that registers the
// worker and as the worker itself, following coi-serviceworker
// (https://github.com/gzuidhof/coi-serviceworker).

if (typeof window === 'undefined') {
  // The worker. The origins to allow arrive in its own URL, so they survive
  // the worker being stopped and restarted.
  const allowOrigin = new URL(self.location.href).searchParams.get('allow');

  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (event) =>
    event.waitUntil(self.clients.claim()),
  );

  self.addEventListener('fetch', (event) => {
    const { request } = event;
    // Only this origin's own responses get the header. It authorizes sharing
    // bytes that this origin's server supplies, so it must not be added to
    // another server's responses.
    if (!allowOrigin || new URL(request.url).origin !== self.location.origin) {
      return;
    }
    event.respondWith(
      fetch(request).then((response) => {
        if (response.status === 0) {
          return response;
        }
        const headers = new Headers(response.headers);
        headers.set('Cross-Origin-Storage-Allow-Origin', allowOrigin);
        return new Response(response.body, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
      }),
    );
  });
} else {
  // The page.
  (() => {
    const script = document.currentScript;
    const reloadedBySelf = sessionStorage.getItem('cosReloadedBySelf');
    sessionStorage.removeItem('cosReloadedBySelf');

    // Configure through `data-allow-origin` on the script element, or through
    // a global `cos` object set before this script runs.
    const cos = {
      allowOrigin: script.dataset.allowOrigin ?? '',
      scope: undefined,
      shouldRegister: () => !reloadedBySelf,
      doReload: () => location.reload(),
      quiet: false,
      ...window.cos,
    };
    const log = (...args) => !cos.quiet && console.log(...args);

    // Accepts an array of origins or a string separated by spaces or commas,
    // and normalizes it to the header's comma-separated form.
    const allowOrigin = (
      Array.isArray(cos.allowOrigin)
        ? cos.allowOrigin
        : cos.allowOrigin.split(/[\s,]+/)
    )
      .filter(Boolean)
      .map((origin) => new URL(origin).origin)
      .join(', ');

    if (!allowOrigin || !cos.shouldRegister()) {
      return;
    }
    if (!window.isSecureContext) {
      log('cos-serviceworker: not registered, a secure context is required.');
      return;
    }
    if (!navigator.serviceWorker) {
      log(
        'cos-serviceworker: not registered, service workers are unavailable.',
      );
      return;
    }

    let reloading = false;
    const reload = (reason) => {
      if (reloading) return;
      reloading = true;
      log(`cos-serviceworker: reloading, ${reason}.`);
      sessionStorage.setItem('cosReloadedBySelf', reason);
      cos.doReload();
    };

    // A new worker, or one with a changed list, takes over this page through
    // `clients.claim()`. Reloading only then guarantees that the reloaded
    // document comes from it. Reloading earlier, while it still installs,
    // can load the document from the network.
    navigator.serviceWorker.addEventListener('controllerchange', () =>
      reload('the worker now controls this page'),
    );

    const url = new URL(script.src);
    url.searchParams.set('allow', allowOrigin);
    navigator.serviceWorker.register(url, { scope: cos.scope }).then(
      (registration) => {
        log('cos-serviceworker: registered', registration.scope);
        // An active worker that doesn't control the page, for example after
        // a hard reload.
        if (registration.active && !navigator.serviceWorker.controller) {
          reload('the worker is active but does not control this page');
        }
      },
      (error) => console.error('cos-serviceworker: failed to register', error),
    );
  })();
}
