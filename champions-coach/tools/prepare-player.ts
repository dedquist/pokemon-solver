import { mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { importSmogon } from './import-smogon-priors';
import { smogonPriorPath } from '../src/smogon-priors';

const checksum='75bb575a3c16ac0117b6bb661f6c135d154e4fbf6fac75fda9e5391ac9c52b7a';
if(!await Bun.file(smogonPriorPath).exists()){
  try {
    const response=await fetch('https://www.smogon.com/stats/2026-11/chaos/gen9championsvgc2026regmc-0.json',
      {signal:AbortSignal.timeout(30000)});
    if(!response.ok)throw Error('HTTP '+response.status);
    const raw=await response.text();
    if(Bun.CryptoHasher.hash('sha256',raw,'hex')!==checksum)throw Error('Okänd dataversion');
    const data=importSmogon(raw,'2026-11',true);
    await mkdir(dirname(smogonPriorPath),{recursive:true});
    await writeFile(smogonPriorPath,JSON.stringify(data),{flag:'wx'});
  } catch(e) {
    console.warn('Saknar verifierad publik setstatistik. Kör utan katalog. Elo gäller med katalog.',String(e));
  }
}
