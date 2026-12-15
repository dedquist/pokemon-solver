# Champions Coach

Lokal TypeScript-CLI för efterhandsanalys av sparade slutspel i Pokémon Champions Reg M-D-dubblar. Showdown är låst till `7aa073fb2e466ad984fa24619312f87e42543a46`.

## Kör lokalt

Installera Node och Bun. Kör från projektmappen.

```powershell
bun install --frozen-lockfile
bun run test
bun run analyze -- --input examples/saved-position.json --time-ms 5000 --seed 42
bun run analyze -- --input examples/speed.json --node-budget 64 --json
bun run validate:rockslide
```

En jämförelse med fast nodbudget och samma frö blir reproducerbar när tidsgränsen inte bryter körningen. `--max-depth` anger högsta sökdjup, normalt tre turer. `--hp-only` byter till en ren HP-värdering för jämförelser. `bun run make:demo` och `bun run tools/create-speed-demo.ts` återskapar exemplen efter att simulatorn byggts.

## Lägen och set

Analysfilen innehåller spelarens observation, evidens och ett separat Showdown-snapshot per komplett scenario. Skapa varje snapshot från uttryckligt valda set. Sparade privata originalset och resultat från View Log hör till verifieringen efter analysen. CLI:t kontrollerar att scenarierna delar tur, egen lagvy, synlig HP, statsteg, väder och terräng. Projektet tar emot redan konstruerade scenarier. Rekonstruktion av snapshots från full matchhistorik återstår.

Om `ownChoices` och respektive `opponentChoices` utelämnas läser coachen Showdowns begäran och räknar upp lagliga drag och mål. Exempel med angivna listor granskar en mindre del av dragmatrisen. Flaggan `--allow-reserves` utökar det sparade beslutsläget med byten, tvingade ersättare och Mega Evolution. Se även [Showdown-tillägget](../champions-showdown-local/README.md) för lokal analys av offentligt matchprotokoll och egen request.

Importera en daterad lokal katalog eller en kompatibel HTTPS-fil via `bun run import:sets -- source.json catalog.json`. Indata innehåller `format`, `name`, `period` och `records`. Varje post innehåller `species`, `moves`, `nature`, `ability`, `item`, `evs` (Champions Stat Points) och `count`. Ange `weightBasis: "observed-joint-counts"` när underlaget faktiskt innehåller gemensamma frekvenser för hela set. I övriga fall märks vikterna som modellantagande. Importen sparar kontrollsumma och slår ihop identiska kompletta set. Fördela hela set till scenarier före analys.

Canekos Limitless-lagblad saknar Stat Points. Fullständiga gemensamma setfrekvenser från Pikalytics Top Teams har ännu inte verifierats. Exempelvikterna är syntetiska. Lagblad med saknade värden ligger under `partialProfiles`. Utebliven Drizzle kan användas som bevis först med `coverage: "complete"`, väderfritt fält och `suppressed: false`.

## Vad rapporten mäter

Showdown återställer en klonad snapshot för varje prov och använder parade frön över dragmatrisen. Fördjupningen simulerar ytterligare turer under en fast fortsättningspolicy. Varje sida väljer från sin egen dragbegäran, utan tillgång till den andras val. Skadeval får högre vikt än övriga. Policyn prioriterar dragpar som undviker direkt skada mot en partner, redan aktiv eller dubbel Tailwind, upprepat Protect och för sen Fake Out. Den robusta jämförelsen räknar fortfarande med de lagliga svaren. Rapporten använder senaste djup som uppnått minsta antal prov för alla jämförelser och visar även vilken djupaste gren budgeten räckte till.

Vid matchslut ger Showdown vinst, oavgjort eller förlust värdet +100, 0 eller −100. För öppna lägen använder sökningen 35 % material, 45 % faktiska KO i ett kort simulatorprov och 20 % genomförda drag i samma prov. Värdena är heuristiska fördelspoäng. Den fristående lägespoängen före sökning är en enklare uppskattning från indata.

- **Robust rent val** maximerar den lägsta genomsnittspoängen bland modellerade scenarier och svar.
- **Förväntat val** väger varje svar enligt den angivna motståndarpolicyn och varje scenario enligt sin posterior.
- **Blandat val** använder samma dragfördelning i varje scenario. Motståndaren kan anpassa sitt svar efter sitt eget set. Optimeringsgapet i rapporten mäter approximationen i den beräknade dragmatrisen. Det omfattar inte osäkerhet över frön eller setunderlag.

Rock Slide-kontrollen använder 10 000 försök och mäter träff per mål och flinch per träffat mål separat.


## Viktat självspel

Kör `bun run self:play -- --games 250 --seed 2081` från projektmappen. Båda sidor använder samma viktade fortsättningspolicy som coachen använder efter första turen. Varje sida drar sex olika arter, utan återläggning och proportionellt mot artens rapporterade användningsvikt bland återstående arter. Fyra tas med i matchen i den slumpade lagordningen. Showdown validerar varje set och varje helt lag. Med `--pool` går det att ange en egen fil med samma struktur som `examples/self-play-pool.json`.

Den medföljande poolen använder Pikalytics artvikter för nio arter i Reg M-D. Set, statpoäng och fördelningen mellan de två Pelipper-varianterna är modellantaganden. Självspel kör Showdown och coachens fortsättningspolicy genom hela matcher.

Loggen i `runs/` är en JSONL-fil med start, dragval och Showdown-händelser per beslut, matchresultat samt en sammanfattning. En tvingad ersättare kan ge en separat post med samma turnummer. Använd `--log` för en egen filsökväg och `--max-turns` för turgräns. Loggfilen skapas exklusivt för att skydda tidigare körningar. Fel och turgränser visas separat och ger en felkod.

## Femminuterstest med självförbättring

Kör `bun run self:play -- --train-seconds 300 --seed 48217`. Verktyget läser hela den sparade artstatistiken i `tools/reg-md-usage.json` och bygger en bredare pool från den pinnade Champions-modden. Arter utan observerad frekvens får en låg reservvikt. Drag, statpoäng och föremål samplas under Showdowns regelvalidering. Alla kombinationer ryms inte i ett kort test, och fördelningen för genererade set är ett modellantagande.

De första 60 procenten av tiden jämför tre kandidatvikter mot kontrollpolicyn. Varje kandidat spelar båda sidor med samma lagpar och simulatorfrö. Bästa kandidaten fryses och spelar återstående tid på nya matchpar. Sammanfattningen visar antal giltiga matchpar, poängandel och ett approximativt 95-procentigt intervall beräknat över matchpar. Körningen ändrar inte coachens standardpolicy.

### Kör tills en omgång saknar bekräftad förbättring

Kör `bun run build:sim` följt av `bun run tools/self-improve.ts --baseline 2.4 --seed 60771`. Varje omgång provar närliggande dragvikter mot den regerande vikten, med 225 matchpar per kandidat. Det bästa alternativet får sedan 700 nya matchpar. Tränaren byter regerande vikt om kandidaten tar minst 51 procent av poängen och det approximativa 95-procentiga intervallet ligger över 50 procent. Körningen avslutas vid den första omgången som saknar en bekräftad förbättring. Sökningen gäller enbart exponenten för de befintliga dragvikterna inom intervallet 0,4–6.

Resultatet finns i `runs/plateau-*/result.json` tillsammans med omgångarnas loggar. Resultatfilens fält `best` anger bästa verifierade exponent från körningen.

## Importera videoreplay

Replayläget använder ett sparat Showdown-beslutsläge, en `champions-observation/1`-fil och en JSON-kontext. Exemplet nedan förutsätter att coachen och videoprojektet ligger i syskonmappar. På den lokala Windowsdatorn kan videomappen heta `Champions-Video-Lokal`.

```powershell
bun run analyze -- --input examples/replay-base.json --replay ../champions-video-lokal/examples/pelipper-decision-v1.jsonl --replay-context examples/replay-clear.context.json --json
bun run analyze -- --input examples/replay-base.json --replay ../champions-video-lokal/examples/pelipper-decision-v1.jsonl --replay-context examples/replay-missed.context.json --json
```

Gemensamt slutprov med videoprojektets replayfilter körs med `bun run tools/verify-replay.ts ../Champions-Video-Lokal` efter `bun run build:sim`. I en vanlig klon kan mappnamnet skrivas `../champions-video-lokal`.

Kontexten anger kontraktsversion, korrekt tur, `decisionAt` med tidszon, källans typ och etikett, samt `generation` (`null` för äldre loggar utan generation). `confirmations` knyter en granskad rad till Pokémonens bekräftade sida, aktiva plats (1 eller 2) och art. Stödda typer är `ability-activated`, `move-revealed` för ett bekräftat eget drag, `ability-did-not-activate` för bekräftat utebliven osupprimerad Drizzle på väderfritt fält samt `hp-at-decision` för ett stabilt, synkroniserat HP-intervall. För den syntetiska Pelipper-filen väljer `fixture` rätt separat testvariant. Utelämna fältet vid riktig analys.

Gränsen är inkluderande. Testfacit och efterföljande rader går aldrig till inferensen. Ett källbyte eller en ny generation avslutar föregående tagning. Skymda rader behålls i revisionsinformationen och ändrar inga setvikter. Ett bekräftat HP-intervall kan utesluta oförenliga snapshots. Det ersätter inte simulatorns HP. Bara rader på den sparade beslutsturen tillämpas automatiskt. Vid saknat eller oförenligt basläge avbryts analysen.

Det sparade läget måste fortfarande skapas manuellt. Det behöver en verifierad tur, aktiva Pokémon, HP, fält- och dragstatus och konkreta scenarier för dolda set. Replaykopplingen tolkar inte OCR-text och återskapar inte ett läge eller en tidigare tur från video. Körningen sker lokalt efter matchen.

För ett beslut som förutsätter avläst evidens kan replaykontexten ange `requireEvidence: true` och `decisionMediaTimeSeconds`. Då krävs att de listade bekräftelserna går att använda. En manuellt kontrollerad tur för en rad med okänd tur anges som `confirmedTurn` på bekräftelsen. En HP-rad måste gälla samma panel som den bekräftade platsen. För en batch som delar registreringstid stänger mediagränsen ute senare videorader. Ange även `matchId` när inspelningen har ett sådant.

### Verifierade videobeslut

```powershell
bun run analyze -- --input model.json --replay observations.jsonl --replay-context cutoff.json --video-decision --json
```

Det här läget tar ett öppet dragval i dubblar. `cutoff.json` anger `contractVersion: "champions-observation/1"`, `decisionRecordId`, `matchId`, `generation`, `source`, `decisionAt` och för fil `decisionMediaTimeSeconds`. Turen hämtas från den valda raden. Ett eventuellt `turn` i kontexten måste stämma med raden. En senare tur, en ny dragbegäran eller en `move_request_closed` före gränsen gör den valda begäran inaktuell. Läsaren ska markera stängning vid dragbekräftelse eller när den öppna menyn försvinner. Ett saknat menyläge märks med okänd observation.

Begäran är en `screen_observation` på känd tur med tydlig täckning i regionen `move_request`. Den ska vara observerad och stabil. `observation.value` innehåller följande verifierade uppgifter.

- `contractVersion: "champions-move-decision/1"`, `phase: "move"` och `player: "p1"` eller `"p2"`.
- `active.p1` och `active.p2` innehåller två objekt i platsordning. Varje objekt har `species`, `status` (tom sträng för frisk), `boosts` (`atk`, `def`, `spa`, `spd`, `spe`, `accuracy`, `evasion`) och `hpRecordId`. HP-raden ska gälla rätt panel, ha samma kända tur, komma före gränsen och innehålla ett stabilt `hpPercent`-intervall. HP-radens `observation.value.moveRequestId` refererar till begärans id.
- `field` innehåller `weather` och `terrain` som Showdown-id:n (tom sträng när respektive effekt saknas), samt `trickRoomTurns`, `tailwindTurnsP1` och `tailwindTurnsP2` som verifierade återstående turer. Noll betyder att effekten saknas.
- `ownChoices.slot1` och `ownChoices.slot2` innehåller vardera minst ett verifierat tillgängligt val med namn eller id i `move` och ett bekräftat `targetLoc`. Showdown-positionerna är 1 och 2 för motståndaren, −1 och −2 för egen sida, och 0 när målet väljs automatiskt. En avläst dragtext ska sakna en sådan post om tillgänglighet eller mål är osäkra.

Adaptern avgränsar raderna till samma match, källa, generation och båda tidsgränserna. Villkoren kontrolleras mot Showdowns egna begäranden, PP, dragstatus och lagliga mål i varje kvarvarande scenario. Bara den gemensamma uppsättningen verifierade dragpar går till sökningen. Spelloggen och förhandsinlagda draglistor, utfall eller evidens i modellen används inte i detta läge. HP får ligga på olika exakta värden inom intervallet i olika scenarier. Fält som ännu inte syns används som hypoteser bara när det finns ett uttryckligt Showdown-scenario för dem.

Senare turer kräver matchande `search.scenarios` vid samma beslut. På tur ett får modellen i stället ange `openingScenarios` med ett `setId` per positiv vikthypotes och `teams.p1` och `teams.p2` med `team` (sex fullständiga Showdown-set) och `picked` (fyra unika startindex i ordning). Då skapas öppningslägena med den pinnade simulatorn. Vikterna kommer från `opponentSets`. Om någon nödvändig observation saknas, inget scenario passar eller ett verifierat dragpar saknas blir utfallet `abstained`. Videosökningen föreslår bara vanliga dragpar som finns i begäran.

Med `--json` redovisas adapterns `videoDecision.adapterMs` separat från motorns `search.elapsedMs`. Båda är lokala CPU-/väggklockmätningar för det steget och omfattar ingen OCR, filfångst eller väntan på en spelbild.

För en inspelad öppning där menyn visar den första aktiva Pokémon före den andra kan användaren förbereda sitt eget fullständiga lag och plockordning. Ange `usePreparedOpeningTeam: true` och utelämna `ownChoices.slot2`. Detta gäller bara tur ett från `openingScenarios` med minst ett verifierat drag och mål på plats ett. Plats två härleds då från de gemensamma lagliga simulatorvalen. Spelarens egna uppgifter måste komma från spelarens lag före matchstart. Markera `observationMethod: "manual"` om någon har läst av raderna från inspelningen. Rapporten skiljer sådana rader och användarens lag från simulatorns scenarier.

Vid tidsstyrd uppspelning kan samma CLI-anrop få `--video-publication-context now.json`. Efter sökningen läser CLI:t observationsloggen igen och kräver en ny tydlig, stabil `decision_phase`-rad för samma beslut med `observation.value: { "phase": "move", "moveRequestId": "…" }`. Kontexten innehåller aktualiserade väggklock- och filgränser. När menyn byts, exempelvis till `forced_switch` inom samma tur, ska avläsaren avsluta begäran eller skriva en ny fasrad. En senare fasrad som åter pekar på den gamla begäran återställer den inte.

### Speed och setstatistik

En `speed-order`-bekräftelse knyter en jämförelse till en observerad `match_event` på beslutsturen. Den som granskat replayen behöver fastställa båda identiteterna, att båda tillhörde samma ordningsgrupp och att ordningen bestämdes av oförändrad Speed med en slumpad ordning vid lika Speed. För en Drizzle-jämförelse måste det exempelvis vara samma samtidiga inträde, båda förmågorna måste vara kända och den första regnaktiveringen måste gå att attribuera. Showdown kan visa bara väderkällan som satte regnet först.

```json
{
  "recordId": "confirmed-order",
  "kind": "speed-order",
  "side": "p2",
  "slot": 1,
  "species": "Pelipper",
  "comparedTo": { "side": "p1", "slot": 1, "species": "Gholdengo" },
  "context": "unmodified-speed",
  "relation": "before"
}
```

Använd jämförelsen enbart när prioritet, Trick Room, Speed-modifierare som Tailwind eller Choice Scarf, och andra effekter på ordningen har uteslutits för observationen. En bekräftad ordning multiplicerar vikten för hela setet med 1 om den följer Speed, 0,5 vid lika Speed och 0 om ordningen är omöjlig. En rad med missad täckning används inte. JSON-rapporten visar varje jämförelse i `replay.speedEvidence` och de kvarvarande scenariernas omodifierade Speed, effektiva Speed och Showdowns ordningsvärde vid lika prioritet i `search.speedByScenario`. Kör regressionen med `bun test test/replay.test.ts` efter `bun run build:sim`.

Katalogimportens `coverageBySpecies` visar hur många poster per art som har kompletta set respektive saknar uppgifter. Vikterna för kompletta set summerar till 1 inom den kompletta delen för varje art. Showdex [Bakedex-katalog](https://raw.githubusercontent.com/doshidak/bakedex/master/public/v1/buns) märker sitt Champions VGC-användningspaket som Reg M-B. Därtill redovisas moves, items, abilities och Nature/SP-spreads i egna fördelningar. En sådan fördelning ger underlag för kandidater och öppet deklarerade modellvikter. För att märka vikter som observerade setfrekvenser krävs gemensamma frekvenser för hela set i Reg M-D.

## Lagval från team preview

```powershell
bun run preview -- --input examples/preview.json --policy-seed 96 --point-tolerance 8
```

Indata innehåller egna sex kompletta set, synliga motståndare i `visible` och en eller flera viktade hypoteser med sex lagliga set. Om färre än sex motståndare syns ligger de synliga först i varje hypotes i samma ordning som i `visible`. Varje synlig post kan även ange bekräftade drag, item eller ability. Återstående platser är antaganden. Lagen valideras av Showdown.

Rapporten rangordnar 360 ordnade fyror. De två första i ett `team 1234`-protokoll blir leads i angivna fältplatser. De två sista får egna reservindex, som används vid byten och automatval. Leadplatsen avgör hur mål adresseras. Previewheuristiken ger samma poäng vid byte av ordningen inom ett par. Den väger typmatchning, dragens styrka och träffsäkerhet, STAB och Showdowns värden för anfallsstat, försvarsstat och omodifierad Speed. Förmågor, items och dynamiska fälteffekter ingår ännu inte i previewpoängen. Hypoteserna hålls hela. Förväntat värde använder en likformig motståndarpolicy över lagliga ordningar och den robusta poängen tar det sämsta svaret bland hypoteserna.

## Lottning

```powershell
bun run analyze -- --input examples/speed.json --seed 42 --policy-seed 96 --point-tolerance 16 --json
```

`--policy-seed` styr endast lottningen av rapportens rekommendation. `--seed` styr sökningens simuleringar. Sökning med `--allow-reserves` kan även analysera frivilliga byten, tvingade ersättare och Mega Evolution i ett sparat beslutsläge. Fullständiga listor kan kräva en högre nodbudget. Rapporten visar vikterna, det dragna valet och poängskillnaden mot det rena maximinvalet. För draganalysen värderas dessutom den lottade fördelningen och jämförs med blandad maximin under samma dolda setmodell.

Med modellens heuristiska poäng styrs urvalet av `--point-tolerance` och valfri `--relative-limit`. Den senare begränsar tappet som andel av absolutbeloppet av bästa poängen. Om du har externt kalibrerade sannolikheter för den aktuella positionen kan du ange `--calibration` med en JSON-fil innehållande `schemaVersion: 1`, `source` och `probabilities` per exakt protokoll. Då används `--win-floor`, med standardvärdet 0,10, och relativ gräns räknas mot bästa sannolikhet. Coachen skapar inga kalibrerade vinstsannolikheter. Om filtret lämnar fördelningen tom visas bästa lagliga alternativ som varning och ingen lottning görs.

## Parallellt självspel och policytest

```powershell
bun run build:sim
bun run tools/experiment.ts --workers 3 --development-pairs 8 --holdout-pairs 16 --seed 58112 --log runs/paired-example.jsonl
bun test
```

Varje par använder samma lag och stridsfrö med policyerna på varsin sida i de två matcherna. Policyfröna har egna strömmar. I experimentet lottas hela lagplaner, drag, byten och tvingade ersättare. Samma enklare team-preview-policy används av båda sidor utifrån deras egna lag. En ensam skrivare samlar resultaten efter par-ID i en ny JSONL-fil. Loggen innehåller lag, val och vikter per runda samt Showdowns händelser.

Utveckling rangordnar kandidatpolicyer med genomsnittlig matchpoäng minus L2-straff mot frysta exponentpolicyer 1 och 4,8. Använd `--regularization` för styrkan och `--policies` för en egen JSON-array med kandidatvikter. Varje kandidat har `name`, `exponent` och valfria `intercept`, `penalty`, `switchBias`, `megaBias`, `interaction` och `temperature`. Gränsvärden kontrolleras vid start. Efter urval körs bara den valda kandidaten på en annan fröström och en disjunkt uppsättning basarter, så lag och set hålls isär. Försöket stannar vid den förvalda budgeten. Avkortade par redovisas separat. Intervallen bygger på parpoäng och beskriver osäkerheten i den genererade testfördelningen.

### Experiment med positionsvärdenät

```powershell
bun run build:sim
bun run tools/train-value.ts runs/value-pilot-67381 --pilot
bun run tools/train-value.ts runs/value-67381
```

Använd en ny utdatakatalog per körning. Experimentet tränar ett litet nät med 12 dolda noder och sparar `checkpoint.json`, tre JSONL-filer med positioner och `summary.json` under den lokala, git-ignorerade katalogen. Frö 67381 och tre workers används i båda körningarna. Huvudprovet tilldelar 60, 15 och 18 matchpar till träning, validering och sluttest. En kontroll stoppar lagöverlapp mellan delarna. Speglade matcher hålls ihop och hela paret utgår om någon match saknar ett slutresultat. Sluttestet använder två andra referenspolicyer.

Samma versionssatta encoder används i självspel och i jämförelsen. Den läser exakta egna värden, motståndarens synliga HP och tillstånd från Showdowns offentliga logg samt viktade antaganden för synliga arter från lokala katalogen. Annars används artens basvärden. Checkpointen innehåller kontrollsumman för katalogen. Den okända motståndarens exakta set och matchfrö ingår inte i indatan.

A/B-provet jämför endast det första dragparet, med samma kortlista av lagliga gemensamma val, motdrag, simuleringsfrön och budget. Motståndarhypoteserna byggs från lagvisning och leads och kontrolleras mot synliga öppningseffekter. Öppningar utan kompatibelt scenario redovisas som bortfall. Vinnande val väljs deterministiskt efter förväntat simulerat positionsvärde. Resten av matchen spelas med samma frysta policyer. Rapporten visar parvis skillnad i matchpoäng, svarstid för sökningen och kalibrering mot sluttestets faktiska resultat. Positioner inom en match är korrelerade. Checkpointen används bara för experimentet.

### Återupptagbar självspelsliga

```powershell
bun run tools/import-pkmn-vgc.ts runs/league-sources/champions-vgc2026-sets.json runs/league-sources/champions-vgc2026-validated.json
bun run tools/value-league.ts runs/value-league
```

Vid nästa start kan `--workers 6` läggas till för att återuppta samma checkpoint med sex arbetare. Standard är tre och intervallet är 1–16. Antalet loggas vid start och påverkar inte vilka lag eller frön som används.

`bun run tools/import-pokepaste.ts runs/league-sources/pokepaste/urls.txt` hämtar och kontrollräknar laglistan. Lägg till `--offline --apply` efter kontrollen för att skriva den delade katalogen från den lokala cachen. Katalogen under `runs/league-sources/pokepaste-regmd.json` innehåller kompletta set, länkar, absoluta antal och andel inom varje art eller form. En unik länk räknas en gång. Frekvenserna beskriver den levererade samlingen. PokéPaste används för utvecklingsmatcher och som standard för tilläggets hypoteser när en Smogon-katalog saknas. Värdenätets befintliga featureunderlag hör till sparpunkten.

### Pokédex och Smogon

`tools/fetch-pokedex-sources.ps1` hämtar battle-tabeller och originalskript
från en pinnad Pokédex-revision. Filmanifestet sparar URL och SHA-256.
`tools/build-pokedex-sqlite.ps1 -Python <python-med-pandas>` bygger den
lokala SQLite-referensen med repots egen `build_sqlite.py`.
`bun run tools/audit-pokedex.ts` granskar BST och vilka Smogon-format som
finns i databasen. Det pinnade Showdown-Dexet styr regler och exakt mekanik
för Champions. [Pokédex-pipelinen](https://github.com/cristobalmitchell/pokedex/tree/b1327ba57ea030b1c3a799bafa987d7dbea0043d/scripts)

För november 2026 saknas Reg M-D i Smogons Chaos-index. Hämtningen stöder
ett uttryckligt val av Reg M-C som proxy via `-AllowRegMcProxy`.
Kör `bun run tools/import-smogon-priors.ts runs/league-sources/pokedex/2026-11-gen9championsvgc2026regmc-0.json 2026-11 --allow-regmc-proxy --apply`
för att bygga den aktiva katalogen. Skriptet kombinerar marginaler för
drag, föremål, förmåga och spread och normaliserar vikterna bland de
högst rankade Reg M-D-lagliga kandidaterna. För Mega-rader förs den
observerade formens vikt tillbaka till den synliga grundformen och den
aktuella stenen. Grundförmågan härleds från tillåtna alternativ. Vikterna
är en modell av setfördelningen i urvalet. [Smogon Chaos, november 2026](https://www.smogon.com/stats/2026-11/chaos/)

Om Smogon-katalogen finns laddas dess usage och setvikter för nya
utvecklingsmatcher och som standard för tilläggets hypoteser. Träningen
kan generera lagliga neutrala set för arter som källan saknar. Tillägget
kräver katalogstöd eller offentligt lagblad för sådana arter.
Lagbygget börjar med Smogons artvikter och väger därefter in lagkamrater
som statistiskt förekommer mer eller mindre ofta tillsammans än artvikterna
ensamma antyder. Mega-rader ingår i sin synliga grundform. Små underlag
utjämnas och vikten begränsas. Showdown validerar fortfarande hela laget.

Både nya träningslag och nya arenor, head-to-head och söktest använder
samförekomsterna. Träningens och testets exakta artkombinationer hålls
isär med den befintliga hashdelningen. Pågående sparade arenor fortsätter
med samma laggenerator som när deras första matcher lottades. Nya
resultat loggar lagpoolens identitet. Egna kataloger via `--opponents`
har företräde i tillägget.

För att fortsätta en sparad liga med sannolikhetsvägt självspel, stoppa den
vid en sparpunkt och kör `bun run tools/value-league.ts runs/value-league --workers 8 --weighted-search`.
Valet sparas i ligans checkpoint efter första färdiga generationen. Träningsmatcherna
med viktad sökning låter de simulerade agenterna känna båda lagens fulla
position. Värdenätet använder fortfarande sina befintliga egna och offentliga
features. Under de två första rundorna jämför sökningen upp till tre
dragpar från den tränade policyn mot två lagliga motdrag. Showdown simulerar
varje gren med ett separat frö. De två första relevanta binära slumputfallen
viktas exakt och den första skaderullen samplas i två lika viktade intervall.
Övriga utfall samplas. Arenan behåller den befintliga policyn för jämförbara
resultat. Träningsloggen visar vilka sökta val som användes och hur många
positioner från dem som gick till värdenätet.

När ligan är ledig kan du köra `bun run tools/value-league.ts runs/value-league --benchmark-workers`. Provet kör samma tränings- och jämförelsematcher med 3, 6, 8, 12 och 16 arbetare, verifierar identiska matchprotokoll och skriver simulerade matchpar per minut till terminalen. CPU-värdet gäller Bun-processen, inklusive dess arbetare, räknat mot antalet tillgängliga logiska processorer. Checkpoint och träningslogg uppdateras inte av provet.

Jämför en sparad generation direkt mot tidigare färdigtestade modeller med `bun run tools/league-head-to-head.ts 3744 --against 608,2048`. Utan `--against` möter kandidaten alla äldre generationer vars fyra ligajämförelser nått testbudgeten. Samma held-out lag och matchfrön används mot varje referens, med sidbyte inom varje matchpar. `--pairs` kan ange en mindre budget för funktionsprov och `--seed` en separat körning för bekräftelse. Analysen rapporterar osäkerhet över referenserna i samma rapport och räknar in osäkerheten från matcher som når turgränsen. Platåbedömning kräver flera oberoende rapporter.

Resultaten sparas efter varje omgång i `runs/value-league/head-to-head/`. Samma kommando återupptar jämförelsen med samma indata. Efter ett hårt avbrott kan en kvarvarande rapportlåsfil behöva tas bort när dess process har verifierats avslutad. Jämförelsen använder den frysta matchpolicyn. Den läser ligans sparpunkter och har egna resultatfiler.

Ligan testar också alla tidigare färdigtestade generationer automatiskt. Varje arena sparar vilka historiska motståndare som ingår och växlar mellan dem, exponent 1, exponent 4,8, startmodellen och närmast föregående modell. En äldre sparpunkt behåller sina befintliga arenaräknare när historiska jämförelser läggs till. Historiska motståndare får en egen felbudget över alla historiska jämförelser. Av varje generations 24 träningspar spelas 18 mot den aktuella policyn. Till de övriga sex lottas frysta versioner ur alla sparade, färdigtestade generationer. Lottningen är reproducerbar och sker utan återläggning tills hela poolen dragits. En ny version läggs till när dess arena är färdig. Innan någon arena blivit färdig används en äldre fryst policy eller startmodellen. Arenamatcher används bara för utvärdering.

Spela en lokal Reg M-D-match mot en sparpunkt med `bun run tools/play-league.ts GENERATION` och öppna `http://127.0.0.1:46317/`. Efter en säker paus kopieras `checkpoint.json` till `checkpoint-paused-genGENERATION.json` i ligans mapp. Spelläget läser den kopian och startar med två slumpade, lagliga lag från ligan. Du väljer fyra och spelar dina egna turer i webbläsaren. Matchen skriver ingen träningsdata.

Lägg till `--search` och öppna `http://127.0.0.1:46318/` för att spela mot samma sparpunkts värdenät med Showdown-sökning. Båda lagens set visas i det öppna testläget. Motståndaren simulerar en tur för varje lagligt eget alternativ mot upp till fyra samplade svar. Samma simuleringsfrön används för alla alternativ, oberoende av matchens framtida slag. Värdenätet poängsätter varje resulterande position och sökningen väljer högst förväntat värde. Lagvalet använder ligans befintliga policy. Om sökbudgeten inte räcker till en full jämförelse väljer den frysta dragpolicyn, vilket visas på sidan.

Jämför sökläget lokalt med `bun run tools/league-search-check.ts 6163 search-2048 12 91471`. Referenserna `legacy`, `exponent-1` och `exponent-4.8` testar mot de äldre dragpolicyerna. `search-GENERATION` ger den äldre sparade modellen samma sökning. Kör samma stickprovsstorlek och frö för en gemensam uppsättning speglade matchpar. Rapporten under `runs/value-league/` visar matchresultat, söktid och hur ofta sökningen fick falla tillbaka. Söktäckningen kan variera med datorns belastning.

Ligan startar från `runs/value-67381/checkpoint.json`. En lärd dragpolicy spelar hela matcher och värdenätet används som baslinje vid policyuppdateringen. Lagvalet är gemensamt och fryst. Tre workers kör parvis självspel mot aktuell policy och frysta versioner. En hash av lagets oordnade basarter gör att varianter av samma sex arter har samma tilldelning till träning eller utvärdering. Källfiler och experimentets utdata hålls lokala under `runs/`.

Spara Smogons årsfil från `https://data.pkmn.cc/sets/championsvgc2026.json` som lokal indata för kommandot. Importören märker kombinerade alternativ och validerar dem för Reg M-D. Ligan läser även den befintliga Reg M-D-katalogen och eventuella lokala `regmc-validated.json` och `regmd-validated.json` i `runs/league-sources`. Källformatet och modellvikterna finns i respektive importfil.

`checkpoint.json` innehåller aktuell generation och pågående utvärdering. Samma startkommando återupptar därifrån. En valfri sista positionsparameter sätter antal iterationer för röktest. Skapa en tom `STOP`-fil i körmappen för att avsluta efter den pågående omgången. Ta bort stoppfilen före en avsiktlig återstart. `progress.jsonl` visar fullföljda och avkortade par, betingade arenaresultat och fel. Vid ett batchfel sparas jobblistan som lokal reproduktion. Artefakter från preliminära testkörningar ska ligga i egna mappar.

Utvärderingen använder frysta ligapolicyer och de historiska exponentpolicyerna 1 och 4,8. Matchpoäng mäts över speglade par och intervallet använder en fördelad felbudget över checkpoints och referenser. Ett arenaprov fortsätter i block medan nya träningsgenerationer körs. Standardcoachen använder fortfarande sin ordinarie sökning. Ligans historiska policyer kan inte användas som ett direkt mått på prestanda mot standardcoachen.

`bun run tools/league-coach-check.ts 8 2 --full` testar ett fryst ligacheckpoint mot standardcoachens rekommendationskod med verifierad egen begäran och offentlig matchlogg. Provet redovisar simulerade val, preliminära val och avståenden. En speglad jämförelse som avbryts redovisas utan matchpoäng. `--infer-missing` kan pröva samma reproducerbara fall med uttryckliga genererade hypoteser för arter utan kompletta katalogposter.

## Experimentell GPU-träning av ett rikare positionsnät

Kör från `champions-coach` efter simulatorbygget och den lokala Smogon-importen.
Exportören använder samma Reg M-D-pool med lagkamratsfrekvenser som ligan,
med parallella Showdown-workers. Hela speglade matchpar hamnar i samma split,
valideringsarterna hålls utanför träningen och cappade par tas bort.

```powershell
bun run tools/export-elite.ts runs/elite-gpu/positions.jsonl 128 8
python tools/train-elite.py runs/elite-gpu/positions.jsonl runs/elite-gpu/model.pt --device cpu --epochs 3
```

Tränaren kräver Python 3.11 eller senare och PyTorch. Använd en separat venv.
Installera PyTorch med CUDA eller ROCm enligt kortet och plattformen. På Windows
med AMD kan `torch-directml` installeras i en egen venv och väljas med
`--device directml`. `--device cpu` ger en referens på samma data. På CUDA
(eller en kompatibel ROCm-byggnad) används pinnade batcher, och BF16 används
när backend stöder det. DirectML kör FP32. Jämför
`train.positionsPerSecond`, valideringstid och exportörens `seconds` innan du
väljer backend och batchstorlek. Explicit valt GPU-läge avbryter om GPU saknas. Kommandot ovan använder CPU eftersom den gick snabbare i pilotens träning på den här Radeon-maskinen. `--device auto` föredrar tillgänglig accelerator.

Checkpoints skrivs atomiskt efter varje epok. Lägg till `--resume` med samma
data, modellstorlek, batchstorlek, seed och inlärningstakt för fler epoker.
Varje träningskörning behöver en egen checkpointfil.

Det experimentella nätet använder ett gemensamt tokenschema för träning och
inferens. Starta batchad inferens med
`python tools/train-elite.py - runs/elite-gpu/model.pt --score --device auto`.
Skicka en JSON-rad per batch med `schema: "reg-md-relational/1"`, ett `id`
och `rows` med `state` och `actions` från encodern. Svaret behåller rad- och
dragordningen och ger värde samt policylogits.

Värdehuvudets mål är utfallet av det färdigspelade partiet. Policyhuvudet lär
sig inledningsvis imitation av frysta exponentpolicyer. Motståndarhypoteser
är upp till två katalogset per art plus återstående okänd vikt. Den här
körvägen täcker lokal självspelsexport, GPU-träning och batchad inferens.
Ligaträningen och tillägget använder sina ordinarie modeller. Matchsökning
med det nya nätet och test av spelstyrka är separata steg.

### Jämför CPU, GPU och trådantal på en annan dator

Kör simulatorbygget och skapa samma lokala Smogon-katalog före provet. Kör
sedan exempelvis `./tools/benchmark-elite.ps1 -Python python -Gpu cuda` från
`champions-coach`. Använd `directml` för den Windows-bakänden och `none`
för endast CPU. Ange `-Pairs 16` för samma matchfrö och matchantal som den
första Radeon-piloten. Varje mätning körs separat. Exporterna måste vara
byteidentiska oavsett antal Showdown-workers. Nätet tränas på samma export
med olika antal PyTorch-trådar och batchstorlekar.

Rapporten `metrics.jsonl` innehåller väggklocktid för kommandona, modellens
faktiska enhetsnamn, sekunder per epok och genomströmning för träning och
validering. Summera medianen för exportfasen och träningen när de körs i
följd. Showdown-simulering och positionskodning kör på CPU medan de batchade
tensoroperationerna, gradienterna och optimeraren använder vald PyTorch-enhet.

### Lokal liga för det strukturerade nätet

Kör från `champions-coach`:

```powershell
bun run tools/elite-league.ts RUN_DIR INITIAL.pt --python PYTHON --device cuda --workers 8 --threads 2 --inference-threads 1 --batch 128
```

Startmodellen behöver samma observationsschema och modellstorlek. Upprepa
kommandot med samma körmapp och startmodell för att fortsätta.
`--generations 1` används för ett generationsprov. En `STOP`-fil i
körmappen pausar efter pågående block. Körmappen låses av en ligaprocess.
Flytta en kvarvarande `running.pid` åt sidan efter en oväntad avstängning
först när både ligaprocessen och dess träningsbarn har avslutats.

Modellen tränar på speglade Showdown-matcher. Av 36 utvecklingspar går 22
till senaste eller regerande nät, sex till exponentbaslinjerna och åtta
till upp till tre frysta nät utvalda från olika delar av historiken.
De övriga 12 paren används för validering. Matchutfallet tränar
värdehuvudet. Policyträningen ger högre vikt åt drag från vinnande matcher.

Arenan börjar med 32 par mot regerande nät och 32 mot vardera
exponentbaslinjen. Var tionde generation, och kandidater som når minst
55 procent mot regerande nät samt 40 procent mot båda baslinjerna i
sållningen, får en separat bekräftelsearena med nya frön. Den använder
512 par mot regerande nät och 64 vardera mot baslinjerna och upp till
tre historiska modeller. Vid ändrat grundvärde för arenapar skalas
budgeten enligt samma förhållanden. Bara bekräftelsearenan kan främja
en kandidat eller bidra till att stoppa ligan.

Båda teststegen använder arter utanför träningsurvalet. Båda sidor har
samma sökbudget om noll simulerade framtida noder. Provet mäter
dragpolicyn i hela matcher. Arenan sparas efter varje block och räknar
turbegränsade matcher som osäkra. En kandidat blir referens när den
nedre konfidensgränsen mot den regerande modellen överstiger 52 procent
och övriga referenser inte visar en säker försämring under 45 procent.
Stopp kräver fyra bekräftelsetest i följd med tillräcklig budget och en
övre konfidensgräns under 52 procent. Befintliga påbörjade arenor från
före ändringen slutförs med sin ursprungliga budget och sina frön.
Alla modeller och körfiler sparas lokalt under `runs/`.
