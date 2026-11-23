import {render} from '@testing-library/react';
import {Theme} from '@astryxdesign/core/theme';

import App from '../App';
import {themes, defaultThemeSlug} from '../astryx-themes';

/** The whole app at a path, as a browser opening that address would show it. */
export function renderApp(path = '/') {
  window.history.replaceState(null, '', path);
  return render(
    <Theme theme={themes[defaultThemeSlug]}>
      <App />
    </Theme>,
  );
}
