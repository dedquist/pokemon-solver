import { mkdir } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';

type Settings = { mode: 'training' | 'inspect'; team?: string; opponents?: string };
export const settingsFile = () => process.env.CHAMPIONS_COACH_CONFIG ??
  join(homedir(), process.platform === 'win32' ? 'AppData/Local' : '.config', 'ChampionsCoach', 'server.json');

export function flagValue(args: string[], flag: string) {
  const index = args.indexOf(flag);
  if (index < 0) return undefined;
  const next = args[index + 1];
  if (!next || next.startsWith('--')) throw new Error('Ange ett värde efter ' + flag);
  return next;
}

async function load(path: string): Promise<Settings> {
  const file = Bun.file(path);
  if (!await file.exists()) return { mode: 'training' };
  const data: Settings = JSON.parse((await file.text()).replace(/^\uFEFF/, ''));
  if (!data || !['training', 'inspect'].includes(data.mode) ||
      (data.team !== undefined && (typeof data.team !== 'string' || !data.team)) ||
      (data.opponents !== undefined && (typeof data.opponents !== 'string' || !data.opponents))) {
    throw new Error('Ogiltig lokal serverkonfiguration: ' + path);
  }
  return data;
}

export async function resolveServerArgs(args: string[], path = settingsFile()): Promise<string[] | null> {
  if (args.includes('--save-config')) {
    const team = flagValue(args, '--team');
    const opponents = flagValue(args, '--opponents');
    const inspect = args.includes('--inspect-only');
    const training = args.includes('--official-training');
    const expected = 1 + Number(inspect) + Number(training) + (team ? 2 : 0) + (opponents ? 2 : 0);
    if (args.length !== expected || (inspect && (training || team || opponents))) {
      throw new Error('Använd --save-config med --inspect-only eller --official-training. --team och --opponents är valfria i träningsläget.');
    }
    const data: Settings = { mode: inspect ? 'inspect' : 'training',
      ...(team ? { team: resolve(team) } : {}), ...(opponents ? { opponents: resolve(opponents) } : {}) };
    await mkdir(dirname(path), { recursive: true });
    await Bun.write(path, JSON.stringify(data, null, 2) + '\n');
    console.log('Serverkonfiguration sparad i ' + path);
    return null;
  }

  // Existing standalone model and inspection commands have their own settings.
  if (args.includes('--model') || args.includes('--inspect-only')) return args;
  const data = await load(path);
  const training = args.includes('--official-training');
  if (!training && data.mode === 'inspect') return ['--inspect-only', ...args];
  return [
    ...(training ? [] : ['--official-training']),
    ...(data.team && !args.includes('--team') ? ['--team', data.team] : []),
    ...(data.opponents && !args.includes('--opponents') ? ['--opponents', data.opponents] : []),
    ...args,
  ];
}
