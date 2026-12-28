import { reactCompilerPreset } from '@vitejs/plugin-react';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import test from 'node:test';

const projectRoot = path.resolve(import.meta.dirname, '..');

const preset = reactCompilerPreset();
const [[compilerPath]] = preset.preset().plugins;
const codeFilter = preset.rolldown.filter.code;

// The build's own compiler and Babel, so the test needs no dependency of its own.
const { OPT_OUT_DIRECTIVES } = createRequire(import.meta.url)(compilerPath);
const { transformSync } = createRequire(import.meta.resolve('@rolldown/plugin-babel'))('@babel/core');

const isSkippedByCompiler = (filename, code) => {
  let isSkipped = false;
  const logger = {
    logEvent: (_filename, event) => {
      isSkipped ||= event.kind !== 'CompileSuccess';
    },
  };
  const { ast } = transformSync(code, {
    ast: true,
    babelrc: false,
    code: false,
    configFile: false,
    filename,
    parserOpts: { plugins: ['typescript', 'jsx'] },
    plugins: [[compilerPath, { logger }]],
  });
  // The compiler logs success for a module that opts out as a whole, and then leaves it as it was.
  return isSkipped || ast.program.directives.some(({ value }) => OPT_OUT_DIRECTIVES.has(value.value));
};

const readReactPerfFiles = () => {
  const config = readFileSync(path.join(projectRoot, '.oxlintrc.json'), 'utf8').replace(/^\s*\/\/.*$/gm, '');
  return JSON.parse(config)
    .overrides.filter(({ rules }) => 'react-perf/jsx-no-new-function-as-prop' in rules)
    .flatMap(({ files }) => files);
};

test('an opt-out counts as skipped for the whole module and for one component', () => {
  const component = (directive) =>
    `export const Probe = ({ run }) => { ${directive} return <button onClick={() => run()} />; };`;

  for (const directive of OPT_OUT_DIRECTIVES) {
    assert.ok(isSkippedByCompiler('module.tsx', `'${directive}';\n${component('')}`), `module: ${directive}`);
    assert.ok(isSkippedByCompiler('component.tsx', component(`'${directive}';`)), `component: ${directive}`);
    assert.ok(!isSkippedByCompiler('comment.tsx', `// '${directive}'\n${component('')}`), `comment: ${directive}`);
  }
});

test('the react-perf rules cover exactly the components the React Compiler skips', () => {
  const skipped = readdirSync(path.join(projectRoot, 'src'), { recursive: true })
    .map((file) => `src/${file.replaceAll('\\', '/')}`)
    .filter((file) => file.endsWith('.tsx') && !file.endsWith('.test.tsx'))
    .filter((file) => {
      const code = readFileSync(path.join(projectRoot, file), 'utf8');
      return codeFilter.test(code) && isSkippedByCompiler(file, code);
    });

  assert.ok(skipped.length > 0);
  assert.deepEqual(readReactPerfFiles().sort(), skipped.sort());
});
