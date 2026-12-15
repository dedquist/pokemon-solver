# Champions Coach Local för Chromium

Tillägget visar rekommendationer från lokala Showdown-beslut och kan läsa officiella matchlägen och replays. Det använder samma lokala Reg M-D-dubbelmotor som `champions-coach`. Popupen aktiverar funktionerna. Loopback är tilläggets enda permanenta värdbehörighet.

## Officiella Showdown

1. Ladda om det uppackade tillägget på `chrome://extensions`. Klicka på tilläggsikonen på matchfliken för att öppna Chromes sidopanel. Panelen kan ligga kvar när du klickar i matchen. Klicka på ikonen igen om du öppnar en ny Showdown-flik och panelen ber om åtkomst till den. Kör `bun run server.ts --inspect-only` från `champions-showdown-local` för lägeskontroll utan lagmodell.
2. Öppna ditt aktuella Champions Reg M-D-dubbelrum på `https://play.pokemonshowdown.com`. Popupen känner igen fliken och visar **Läs matchläge**. Den lokala motorn kontrollerar den egna begäran och den offentliga loggen. Om motståndarens öppna lagblad finns i den offentliga loggen före tur ett visar popupen de delade setuppgifterna.
3. För efteranalys, öppna en offentlig Reg M-D-dubbelreplay på `https://replay.pokemonshowdown.com`. Popupen visar **Granska replay**. Det läget fungerar även när motorn är avstängd. Popupen visar öppningspar, drag, mål, byten, utslagningar och synliga fälteffekter om loggen räcker. Replayläget hämtar bara sidans offentliga `.log` utan cookies. Ingen replay skickas till motorn eller sparas.

Skrivskyddad lägeskontroll är standard för officiella liveflikar. BSS Reg M-D är singlar och ingår inte. En offentlig replay saknar den egna beslutspunkt som krävs för lagliga dragförslag. [Replay-API](https://github.com/smogon/pokemon-showdown-client/blob/master/WEB-API.md#replays)

Sidopanelen kräver Chrome 116 eller senare. Tilläggsikonen är aktiv på de exakta värdarna `play.pokemonshowdown.com` och `replay.pokemonshowdown.com` över HTTPS samt på den lokala simulatorn över HTTP och loopback. Panelen läser ingen annan webbsida. [Chromes behörighet för aktiv flik](https://developer.chrome.com/docs/extensions/develop/concepts/activeTab)

`node test/standard-client-browser.cjs --hosted-fixture` provar den officiella adressen med en fiktiv match och replay i en isolerad Chromium-profil. Testkopian av tillägget får tillfällig testbehörighet för att efterlikna popupens `activeTab`-åtkomst. Det levererade tillägget har ingen permanent åtkomst till de officiella sidorna.

### Experimentellt träningsläge

Använd läget för orankad VGC Reg M-D-träning med en införstådd motståndare. Ett klick på **Lös** startar rådgivningen för den aktiva matchen. Smogon förbjuder direkt spelhjälp i sina turneringar. Verifieringen gäller en isolerad klientfixture. [Showdowns regler](https://pokemonshowdown.com/rules), [Smogons turneringsregler](https://www.smogon.com/forums/threads/tournament-rules-and-general-guidelines.3642760/)

1. Starta från `champions-showdown-local` med `bun run server.ts`. **Mitt lag** i sidopanelen visar HP, stats och föremål från den egna aktuella Showdown-begäran, även utan en startad motor.
2. När du klickar **Lös** kan panelen läsa kandidatlag från Showdowns Teambuilder direkt i matchfliken. Endast lag med rätt format och exakt samma sex arter i samma ordning går till den lokala motorn. Motorn matchar mot de egna stats, drag, föremål och förmågor som kan verifieras. Ett entydigt matchat lag kan användas direkt utan att du först sparar det i tillägget. En tidigare verifierad laguppställning kan användas även efter att ett föremål har förbrukats eller en Mega har ändrat formen.
3. Ladda om tillägget och klicka på **Lös** när ett verifierbart val är öppet. Om motorn är avstängd väntar panelen och försöker igen automatiskt för samma val. Därefter analyserar panelen varje ny komplett begäran i samma match automatiskt, även ett tvingat byte på samma tur. **Pausa** stoppar analys och återförsök. För ett nytt rum behöver du klicka på **Lös** igen.

Vid både dragval och tvingat byte kan servern pröva alternativa motståndarset när direkt skada i loggen avviker från modellen. Ett simulerat råd kräver fortfarande att ett scenario återskapar loggen och den egna aktuella begäran.

När ett motståndardrag blir synligt söker servern först efter kompletta katalogset som innehåller alla drag som samma Pokémon har visat. Saknas en match bygger servern alternativa lagliga set med de observerade dragen och prövar matchförloppet igen. Drag som uttryckligen anropats av andra drag eller har kopierats räknas inte som setbevis. Ett öppet lagblad används som källa för de delade setuppgifterna.

Det senaste lyckade rådet visas som inaktuellt när en ny begäran kommer. Ett längre sökpass körs i en separat tråd. Pausa, en ny begäran eller en stängd panel avbryter arbetet för den gamla beslutspunkten. Med **Lös** väljer spelaren alla drag i Showdown.

Den officiella sidopanelen laddar senaste lokala värdenätet från champions-coach/runs/value-league/checkpoint.json. Starta om motorn för att ta in en ny sparpunkt. Lagval, dragpar och tvingade byten simuleras i den pinnade Showdown-motorn. Alla egna gemensamt lagliga val i modellen jämförs. Sökningen tar två slumputfall per kombination, med likformigt samplade motdrag och viktade laghypoteser. Vid lagval används högst två motdrag per scenario och upp till fyra scenarier, annars högst fyra motdrag och upp till åtta scenarier. Ett avslutat simulerat utfall kommer från Showdowns vinstbesked. Övriga positioner värderas med nätet. När läget eller kontrollpunkten inte kan verifieras avstår boten.

**Spela som bot** använder den aktiva spelarsidan på play.pokemonshowdown.com. Öppna en orankad direktutmaning i Reg M-D med införstådd motståndare och aktivera knappen i fliken som ska spela botens sida. Om du spelar på den andra sidan från samma dator, öppna den i ett separat fönster så att botens matchflik förblir aktiv i sitt fönster. Håll sidopanelen öppen. Boten kan läsa nästa serverbegäran medan animationen släpar efter. Markera **Hoppa över animationer med boten** för att även spola fram botens matchvy automatiskt. **Pausa** stoppar automatspel. Inga utmaningar skapas eller accepteras av tillägget.

För ladder, öppna **Registrerat botkonto för ladder** och spara Showdown-namnet på kontot som Showdown har godkänt som bot. Namnet blir kvar lokalt och måste matcha både den inloggade identiteten och den egna sidan i matchloggen. Registreringen sköts av Showdown. Deras matchmaking begränsar botmatcher till andra botar och människor som valt att möta dem. Klicka på **Spela som bot** för den aktuella matchen. Turneringsmatcher och okända rankade rum spärras. [Showdowns botpolicy](https://www.smogon.com/forums/threads/initial-policy-on-bots.3789528/) · [Matchmakingkoden](https://github.com/smogon/pokemon-showdown/blob/master/server/ladders.ts#L364)

Boten väntar på motorns simulerade slutsvar för varje begäran och skickar lagval, dragpar eller tvingade byten via Showdowns vanliga klient. Preliminära resultat och den mjuka sökbudgeten utlöser inget spelval. Panelen visar när valet har lämnats och väntar på att Showdown går vidare. Ett avvisat val pausar boten så att du kan välja själv. Om Showdowns egen matchtimer hinner stänga valet kan den turen gå förlorad. Kom överens om att spela med matchtimern avstängd om ni vill testa längre sökningar. Om motorn avslutar utan simulerat råd kan du själv slutföra valet på botens sida.

Med samma Playwright-inställningar som fullserverprovet körs automatspelsregressionen med node test/full-server-browser.cjs --autoplay. Den lokala Showdown-servern ska acceptera Fake Out och Mega Tailwind i samma dragpar och öppna nästa begäran.

Vid lagval använder panelen den egna begäran om att välja fyra av sex. Starta analysen när den visas. Om en exakt lagimport saknas bygger servern laget av drag, föremål, förmågor och stats i begäran. Nätet och simulatorn får en legal nature och statspoängsfördelning som återskapar de observerade statsen. Flera fördelningar kan ge samma värden före en formändring och olika värden efteråt. Servern återanvänder laget i samma match. Om du ansluter efter lagval och bara de fyra valda finns i begäran kan ett matchande Teambuilder-lag eller en valfri lokal lagfil via `--team` fylla i resten.

Om Showdown frågar om öppet lagblad före den egna begäran visar panelen en väntestatus. Lagvalet kan analyseras när begäran finns, även om frågans HTML-rader ligger kvar i klientens kö. HTML-raderna skickas aldrig till motorn.

Vid dragval prövar motorn både ordinarie dragpar och Mega-varianter för de egna positioner där den aktuella begäran erbjuder Mega. Varje dragpar får innehålla högst en Mega. En observerad Mega kräver en formändring följd av en Mega-bekräftelse för samma Pokémon. Showdown återskapar då form, typ, förmåga och effekter som Contrary. En offentlig replay visar vilka Mega-utvecklingar som faktiskt skedde. Den visar inte vilka egna alternativ som fanns i den privata begäran.

Lokalt Mega-prov med två syntetiska spelare, officiell klient och full loopbackserver `node test/full-server-browser.cjs --mega`. Använd samma `CHAMPIONS_OFFICIAL_CLIENT` och Playwright-inställningar som för de övriga fullserverproven.

Motståndarhypoteserna använder kompletta set för den synliga laguppställningen. Den medföljande katalogen har begränsad arttäckning och dess set är modellantaganden. Lägg till `--opponents sökväg.json` för att använda en lokal Reg M-D-katalog från `champions-coach`s `import:sets`. Katalogens set kombineras till lagliga lag och modellen kontrollerar dem mot observerat spel. Katalogvikter för enskilda set ger inga observerade lagfrekvenser. En explicit rumsbunden `--model` fungerar för förberedda prov.

Öppna lagblad anger motståndarens synliga art, föremål, förmåga, drag och eventuell nature. Coachen jämför de delade uppgifterna med katalogen. Om ett motsvarande set saknas används lagbladet tillsammans med antagna statspoäng från en katalogpost för arten eller en nollfördelning. Den offentliga loggen och den egna begäran verifieras som vanligt.

Rekonstruktionen provar alternativa öppningsordningar vid Speed ties. För turer med en eller två observerade direkta träffar kan den också prova de tillåtna skaderullningarna med ett begränsat antal omprov. Showdowns offentliga logg och din privata begäran måste båda stämma. Vid avvikelse visas vilken tur och händelsetyp som stoppade den längsta matchningen när motorn har den uppgiften.

När en observerad direktträff motsäger katalogen kan träningsmotorn prova ett begränsat antal hela motståndarset med alternativa föremål, Stat Points och nature. Fysiska attacker kan prövas med Choice Band och specialattacker med Choice Specs. Life Orb prövas separat och dess synliga rekyl ingår i matchningen. Delade lagblad låser avslöjade värden. Showdown måste återskapa den offentliga loggen och den egna exakta begäran innan en ny hypotes används.

Okända historiska händelser och avbruten rekonstruktion loggas lokalt i `decisions.jsonl` bredvid serverinställningarna. Loggen sparar händelsetyp, tur, beslutsfas, orsak och tid. Vid 128 KiB börjar loggen om. En okänd historisk händelse kan göra typen osäker fram till nästa bekräftade inträde.

Du kan spara en egen katalog eller lagfil för framtida starter. Inställningarna lagras utanför projektet i `%LOCALAPPDATA%\ChampionsCoach\server.json` på Windows. Kommandot med `--save-config` sparar inställningarna och avslutas. En vanlig start med flaggor skriver inte till filen. `--inspect-only` åsidosätter sparat träningsläge under den körningen.

```powershell
bun run server.ts --save-config --opponents ".\catalogs\reg-md-doubles.json"
bun run server.ts
```

`catalogs/reg-md-doubles.json` ingår i standardkatalogen och innehåller kompletta exempelset för Froslass, Heatran, Rillaboom, båda Basculegion-formerna, Staraptor och Kingambit. Seten har lika modellvikt och gäller Champions VGC Reg M-D-dubblar. Heatran har noll statspoäng som antagande eftersom fördelningen saknas. Basculegion-F har en egen specialattackerande hypotes. Om du vill använda just den filen som enda katalog, kör följande från `champions-showdown-local`.

```powershell
bun run server.ts --official-training --opponents ".\catalogs\reg-md-doubles.json"
```

#### Smogon och PKMN

Vid kontrollen 6 december 2026 saknades den exakta M-D-filen både i PKMN:s set- och exempellagsindex. Reg M-C har publicerade exempellag. Importen kontrollerar hela lag i både källformatet och pinnad M-D och exporterar unika, kompletta set till en valfri lokal katalog. Resultatet behåller M-C som källformat. Modellvikten är likformig över distinkta set per form. Kontrollen gav 77 unika set från 13 lag och täckte 38 av 319 valbara arter och former i den pinnade validatorn. Nämnaren omfattar former som har minst en validatorgodkänd startuppsättning, utan rena stridsformer. [PKMN:s set-API](https://pkmn.github.io/smogon/data/sets/) · [PKMN:s exempellag för Reg M-C](https://data.pkmn.cc/teams/gen9championsvgc2026regmc.json)

Hämta och konvertera exempeldata från `champions-showdown-local`.

```powershell
Invoke-WebRequest "https://data.pkmn.cc/teams/gen9championsvgc2026regmc.json" -OutFile "$env:TEMP\reg-mc-sample-teams.json"
bun run ../champions-coach/tools/import-pkmn-teams.ts gen9championsvgc2026regmc "$env:TEMP\reg-mc-sample-teams.json" "$env:TEMP\reg-mc-examples-validated-for-reg-md.json"
bun run server.ts --official-training --opponents "$env:TEMP\reg-mc-examples-validated-for-reg-md.json"
```

Smogons novemberfil för Reg M-C innehåller separata fördelningar för bland annat drag, föremål, förmågor och statsspridningar. Spara den som Reg M-C-underlag för framtida modellering. Exempellagsimporten använder hela set och tar ingen statistik från chaos-filen. [Smogons Reg M-C-statistik för november 2026](https://www.smogon.com/stats/2026-11/chaos/gen9championsvgc2026regmc-0.json)

`node test/standard-client-browser.cjs --hosted-training-fixture` startar motorn med en syntetisk lagimport och lokal katalog. Provet kontrollerar lagval och dragpar i två separata fiktiva rum, avstående när ett set saknas och att gamla råd försvinner.

## Kör lokalt

Kör från `champions-showdown-local`. Projektet förutsätter att syskonmappen `champions-coach` har sina befintliga beroenden och den pinnade simulatorn byggd.

```powershell
bun --cwd ../champions-coach run build:sim
bun run test/fixtures.ts ./fixtures
bun test --timeout 30000
bun run server.ts --model fixtures/preview-model.json --capture fixtures/preview-capture.json
```

En separat Chromium-testprofil kan läsa uppackade mappen `extension` via tilläggssidan. Öppna `http://127.0.0.1:48731/capture?tab=capture-a` och välj **Analysera sparad flik** i popupen. Samma inspelning kan väljas från disk via popupen. För dragval eller tvingat byte kör du servern med motsvarande par av filer med prefix `move` eller `switch`.

## Vad coachen får

- Inspelningen `champions-showdown/1` förankrar offentliga protokollrader, vald spelarsida och eventuell egen request i rum, flik, inspelnings-ID, tur, radgräns och request-ID. Vid flera rum exporteras ett rum åt gången. En `split` använder bara den offentliga halvan. Requestfält kopieras från en tillåten lista för den egna spelarsidan. Främmande requests, privata fält, rader efter gränsen, kontonamn och chatt skickas inte med.
- En vanlig sparad Showdown-replay i JSON med `log` eller ren protokolltext kan läsas direkt. Importkommandot nedan skapar en versionsmärkt inspelning från en offentlig fil och en separat egen request, om den finns. För drag och byten krävs den egna requesten. För team preview räcker ett matchande offentligt prefix och egna manuella set. Radgränsen anges som antalet råa loggrader före beslutet och ska ligga efter ett komplett event.
- Serverns lokala modell anger egna sex set, hela alternativa motståndarlag och en seed och modellerad valhistorik per hypotes. Historiken spelas om med Showdown. Ett genererat läge måste ha exakt samma filtrerade offentliga protokollprefix och egen request som inspelningen innan det används. Filerna i `fixtures` använder två alternativa hela lag. En vanlig replay kan kräva manuellt arbete med hypoteser, historik och seed. Verktyget avstår när inget läge matchar. Det finns ingen generell rekonstruktion av en godtycklig offentlig replay.
- Lagval använder motorns previewfunktion. För dragval förväljs upp till tolv lagliga par per sida och motståndarhypotes för att begränsa lokal söktid. Tvingade ersättare räknas upp av Showdown. Poängen är en heuristik. Popupen visar förslag och skickar inga spelkommandon.

```powershell
bun run import-replay.ts --public replay.json --own-request request.txt --room battle-local-regmd-1 --tab capture-a --capture local-run-001 --side p1 --turn 1 --through 48 --request-id 2 --output capture.json
```

Ange filens faktiska radgräns. `request.txt` kan innehålla ett eget `sideupdate`-paket, en ensam `|request|`-rad eller själva requestobjektet.

## Skrivskyddat lokalt simulatorrum

Kör från `champions-showdown-local` med ett fiktivt modellunderlag:

```powershell
bun run server.ts --model fixtures/move-model.json --local-room
```

Öppna `http://127.0.0.1:48731/battle-coach?tab=capture-a&room=battle-local-regmd-1`. Klicka **Analysera lokalt matchrum** i tillägget. Använd `preview-model.json`, `move-model.json` eller `switch-model.json` för att starta den lokala simulatorn vid respektive beslut. Testläget använder första hypotesen och dess förhandsvalda historik för att driva ett separat Showdown-test. Motorn bedömer samtliga kompatibla modellhypoteser.

Testfliken tar emot en observation från Showdowns normala åskådarekanal och den egna spelarsidans request. Tillägget kan bara läsa den aktiva loopback-fliken med rätt rum och flik-ID. Det gör en ny kontroll före visning och döljer rådet om tur, request, rum eller flik ändras medan popupen är öppen. HTTP-gränssnittet har inga spelkommandon. Den här simulatorfliken finns kvar som reserv tillsammans med filimport.

## Lokal officiell Showdown-klient

Öppna ett matchrum i en lokalt körd officiell Showdown-klient på loopback. Klicka **Analysera Showdown-klient** i popupen. Tillägget läser den egna sidans aktuella request och matchens synliga protokoll i det aktiva rummet. Resultatet binds till Chromium-dokumentet, rummet, turen och request-ID:t och kontrolleras före och efter sökningen. Popupen drar tillbaka råd om den öppna beslutspunkten försvinner. Motorservern behöver ett lokalt modellunderlag vars `source.room` är rums-ID:t och vars `source.tab` och `source.capture` båda är `standard-client`.

`test/standard-client-browser.cjs` provar den officiella betaklienten mot en separat lokal WebSocket-fixture. Den öppnar två fiktiva rum och kontrollerar lagval, drag, tvingat byte, ändrad request, sent svar och frånkoppling. Den klassiska klientstrukturen har fixturetest. Fullserverprovet nedan gäller lokal direktutmaning med tillfälliga utvecklingsgäster.

Bygg den [officiella Showdown-klienten](https://github.com/smogon/pokemon-showdown-client/tree/ce010f8d7c2a526368797e381a5be6b12f23a17b) med dess deklarerade beroenden och `node build`. Klientens `testclient-new.html` behöver också de statiska datafiler som den listar. Spara dem i klientens `play.pokemonshowdown.com/data`. Browserprovet blockerar nätanrop utanför loopback och kan använda lokala kopior för de absoluta dataadresserna. Med samma Playwright-inställningar som nedan:

    $env:CHAMPIONS_OFFICIAL_CLIENT = '<sökväg till det byggda klientrepot>'
    node test/standard-client-browser.cjs

## Full lokal server

Det separata serverprovet använder samma byggda officiella webbläsarklient som ovan och den pinnade Showdown-servern i `champions-coach/node_modules/pokemon-showdown`. Kör från ren checkout med Node 24, Bun, de byggda motorberoendena, klientfilerna och Playwrights Chromium:

    cd champions-coach
    bun install --frozen-lockfile
    bun run build:sim
    cd ../champions-showdown-local
    node test/full-server-browser.cjs

Ange `CHAMPIONS_OFFICIAL_CLIENT` och Playwrights sökvägar enligt ovan. Provet startar den riktiga servern på loopback-port 48732 med två tillfälliga fiktiva utvecklingsgäster och lokala direktutmaningar. Testet verifierar klientens normala egna requests och att servern accepterar dragparet och bytena som den syntetiska testspelaren skickar. Tillägget är skrivskyddat. Testservern utan autentisering ska enbart köras på loopback.

Använd en lokal modell med dina sex exakta set i laguppställningens ordning och en eller flera uttryckligt viktade hypoteser om motståndarens sex kompletta set i den synliga lagordningen. Matchens rums-ID och egen sida anges i modellen. Utelämna hypotesernas `seed` och `history` för lagval och den observationsdrivna vägen. Fullserverprovet bygger sådana modeller från fiktiva exempel i `fixtures/` och använder olika lagval för de två spelarna.

På tur ett hämtar coachen egna fyra i ordning ur den aktuella begäran och identifierar motståndarens två leads ur den offentliga loggen. Den väger motståndarens möjliga reservpar lika inom varje laghypotes. Hypoteser måste återskapa hela den observerade öppningen, inklusive synliga förmågor och effekter, och matcha den egna begäran. Coachen använder ett eget reproducerbart simuleringsfrö. En annan observerad ordning för slumpmässiga öppningseffekter kan därför ge ett avstående. Rådets drag och mål måste vara lagliga i alla kompatibla scenarier. Sökningen jämför upp till sex dragpar per sida, med kortare lista när fler scenarier är kompatibla. Coachen avstår om observationen eller sökbudgeten är otillräcklig.

Fortsättningen simulerar utförda drag ur den offentliga loggen och jämför simulatorns synliga händelser med loggen fram till den egna aktuella begäran. Om en Pokémon slogs ut före sitt drag prövas dess möjliga val som hypoteser. Slumputfall samplas med lokala frön. Förenliga utfall är modellscenarier, och deras vikter är ingen kalibrerad sannolikhet. Drag och mål måste vara lagliga i varje kvarvarande scenario. Ett tvingat byte kontrolleras mot spelarens begäran och alla kvarvarande scenarier.

Vid en ny begäran i samma match kan coachen fortsätta från det senaste verifierade läget när den nya offentliga loggen har samma början. Efter omstart kan coachen spela upp tillgänglig historik från öppningen och återskapa den egna lagordningen från genomförda byten. Den använder samma verifiering vid varje beslut och har ingen gräns vid ett visst turnummer. Förloppet avbryts om fem sekunders återskapande eller gränsen för antalet scenarier överskrids. Dragvärderingen har en separat budget på åtta sekunder.

Coachen avstår vid ofullständig logg eller när den inte kan återskapa förloppet med sina lokala slumputfall och laghypoteser. Efter en observerad flinch prövar den förenliga val för det hindrade draget. Begäran och den återskapade offentliga loggen måste fortfarande stämma. Andra former av `cant`, formbyten och forcerad förflyttning via exempelvis Roar ligger utanför dekodern. Ett pivotdrag som avbryter turen innan tillräckligt många val har blivit synliga kan också ge avstående.

Fullserverprovet kontrollerar lagval och dragpar till och med tur fyra, inklusive frivilligt byte, byte efter Parting Shot och byte efter knockout. Det provar omstart på tur fyra, avstående när en lead, ett drag eller ett tidigare byte saknas och att nya begäranden tar bort gamla råd. Provet visar tid från klick till råd och motorns tid separat. Det verifierade matchförloppet avslutas därefter med uppgivning av en fiktiv testspelare.

Kör `node test/full-server-browser.cjs --complete` med samma inställningar för det separata helmatchprovet. Två fiktiva spelare använder en kontrollerad öppning med Fake Out, Tailwind och ett frivilligt byte. Därefter skickar testspelaren coachens visade råd när det finns. Provet loggar varje begäran, om rådet syntes och skickades, om servern gick vidare, svarstid och eventuellt skäl till avstående. Det kontrollerar även avstående när flinch-raden tas bort från observationen, fyra utslagningar, serverns vinstmeddelande och att sista rådet rensas. Tillägget läser och visar råd under hela provet.

## Avstängd lokal botliga

```powershell
New-Item -ItemType Directory -Path runs -Force
bun run league.ts --local-autoplay --pairs 16 --seed 6625 --log runs/league-repro.json
```

Flaggan aktiverar endast en isolerad simulering i Bun. Ligan har ingen browser- eller nätverkskoppling. Den byter sida i varje par med gemensamma lag och matchfrö, och använder egna policyfrön. Kandidaten använder viktad lottning med exponent 2,4 och möter fasta lokala referenser med exponent 1 och 4,8. Det här mäter de lokala botpolicyerna på testlagen. Rapporten redovisar vinster, förluster, oavgjorda, avbrutna matcher, ett parbaserat osäkerhetsintervall och en lokal ratingskillnad. Den senare beräknas som `400 × log10(p / (1 − p))` mot respektive referens och beskriver enbart testmiljön.

## Experimentell kortlista efter KO-chans

Standardservern använder den ordinarie kortlistan. Experimentet kan köras från
`champions-showdown-local` med en redan byggd simulator.

```powershell
bun test test/damage-shortlist.test.ts
bun run test/benchmark-damage-shortlist.ts
```

Provet använder Showdowns pinnade Champions-mekanik. För stödda enkla attacker
mäts de 16 skaderullningarna med respektive utan crit. Sannolikheten att slå ut
målet rapporteras både vid träff och med miss inräknad. Det gäller om attacken
når det nuvarande målet med det modellerade fältet och setet. För
kortlistan viktas sannolikheten över hela setscenarier. Den är beroende av
scenariovikterna och säger inget direkt om matchens vinstchans.

Smogons [Champions-kalkylator](https://github.com/smogon/damage-calc/blob/master/calc/src/mechanics/champions.ts)
beräknar också skaderullar. Experimentet använder den redan återställda
Showdown-staten för att få effekt av stats, föremål och fält utan att
översätta till en andra motor. Det hoppar över mekanik utanför det verifierade
urvalet, bland annat attacker mot flera mål, ofullständigt stödda föremål
och förmågor, samt ändringar under själva turen. Protect och andra
statusdrag får varsin plats när sådana alternativ finns. Showdown simulerar
hela dragpar mot samma motdragslista med ordinarie slump. Kortlistan kan
använda upp till cirka 120 ms av sökbudgeten på åtta sekunder.

Benchmarken använder fyra fiktiva lägen och två kompletta setscenarier per
läge. Referensen använder en annan RNG-seed och fler prov per gren över
unionen av de båda kortlistorna och samma motdrag. Därmed mäter provet
heuristiskt poängtapp inom de provade alternativen. Tiden inkluderar
kortlistan i experimentet och turens simulering, med matchrekonstruktionen
utanför mätningen.

| Fiktivt läge | Standard (ms) | Experiment (ms) | Standardens poängtapp | Experimentets poängtapp |
| --- | ---: | ---: | ---: | ---: |
| Full HP | 1 593 | 1 323 | 0 | 0 |
| Skadade mål i regn | 744 | 850 | 0 | 6,282 |
| Assault Vest | 862 | 870 | 0 | 0,353 |
| Choice Band | 856 | 934 | 0 | 0 |

Referensen hann med 38–48 prov per gren och de korta körningarna med 3–4.
Båda kortlistorna höll tidsbudgeten i varje läge. Experimentet ändrade
rådet i två lägen och båda ändringarna gav ett sämre referensvärde.
Därför är experimentet avstängt i servern.

Sidopanelen visar vilken fas motorn arbetar i och hur länge beslutet har
analyserats. Den vanliga neurala sökningen visar djup, antalet färdiga
simuleringar och en uppskattad tid till sökpassets slut när den har en
uppmätt takt. Sannolikhetssökningen visar prövade grenar och återstående
tidsbudget. Om kontakten dröjer ändras statusen till väntan på motorn.

## Experimentell sannolikhetssökning med värdenätet

Starta en separat lokal process från `champions-showdown-local` för att prova
sökningen. Ladda om tillägg 0.1.18 och välj **Lös**. Standardservern använder
fortfarande den befintliga sökningen. Slutrapporten från experimentet har en
egen status för skrivskyddad analys, även när den innehåller ett lagligt val.

```powershell
$env:CHAMPIONS_PROBABILITY_ANALYSIS = '1'
bun run server.ts --official-training
```

Varje gren återställs och spelas av den pinnade Showdown-motorn. Vid Showdowns
skaderulle beräknas fördelningen från dess egen skadefunktion. Identiska
skadebelopp vid just den punkten samlas med sina vikter. Showdown avgör
träffchans, crit, turordning, mål, typer, abilities, KO och fortsatta
händelser för den aktuella grenen. Slumpen modelleras som oberoende likformiga
32-bitarsdrag med Showdowns avrundning för varje faktiskt anrop. Endast
avslutade simulatorlägen får fasta utfall, med 100 för vinst, 0 för oavgjort
och −100 för förlust. Resten värderas helt med det lokala värdenätet.
Se [PRNG-koden](https://github.com/smogon/pokemon-showdown/blob/7aa073fb2e466ad984fa24619312f87e42543a46/sim/prng.ts)
och [skaderullen](https://github.com/smogon/pokemon-showdown/blob/7aa073fb2e466ad984fa24619312f87e42543a46/sim/battle.ts#L2424).

Sökningen räknar motdragen likformigt inom varje kompatibel hypotes och
behåller hypotesernas vikter. Råd kräver att alternativets nedre gräns ligger
högst 0,5 nätpoäng under alla andra alternativs övre gräns. Ogenomgångna
grenar ligger kvar i nämnaren och kan ha vilket värde som helst mellan −100
och 100. Intervallet gäller den angivna modellen över motdrag och kompatibla
scenarier. Rekonstruktion av historiken använder fortfarande den befintliga
sökningen efter förenliga förlopp. Nätpoängen saknar kalibrering mot faktiska
vinstchanser.

Arbetet fortsätter i samma sökning efter delrapporterna. Den lokala gränsen
är 30 sekunder per dragval eller byte och 120 sekunder för lagval, med
ett separat tak för antalet körda grenar. En ny begäran gör det gamla rådet
inaktuellt och avbryter arbetet. Rekonstruktionen får återanvända en sparad
intern kontrollpunkt för en senare, strikt förlängning av samma logg och
modell. Motorn avstår vid otillräcklig täckning. Inget system för automatisk
aktivering kopplas till experimentet förrän täckningen är verifierad på
minst 95 procent av beslut med faktisk timer. Inlärda vikter för motdrag,
djupare sökning och en ny nätencoder tillhör kommande utvecklingssteg.

```powershell
bun test test/probability-search.test.ts test/training-stream.test.ts
bun run test/benchmark-probability.ts 8000
```

Benchmarken jämför mot befintlig sökning med det installerade nätet på tre
syntetiska beslut. Den mäter tid och sannolikhetstäckning. Tre lägen räcker
för ett röktest och lämnar spelstyrka och faktisk timertäckning öppna.

## Verifiering och källor

Testerna använder en isolerad Showdown-simulator och mockade Chromium-flikar för att testa sid-, flik- och turbindning. HTTP-testet startar och stänger en riktig lokal server. Tilläggsskripten byggs även med Bun för webbläsarmålet. Ett separat test med headless Chrome, en nyskapad tillfällig profil och DevTools via pipe stannade vid starten. Windows rapporterade att Crashpads namngivna pipe stängdes, och Chrome svarade aldrig på det första DevTools-anropet. Körning av popupen i Chromium återstår. Ingen befintlig profil användes under testet.

- [Pokémon Showdowns simulatorprotokoll](https://github.com/smogon/pokemon-showdown/blob/7aa073fb2e466ad984fa24619312f87e42543a46/sim/SIM-PROTOCOL.md)
- [Pokémon Showdowns simulatorströmmar](https://github.com/smogon/pokemon-showdown/blob/7aa073fb2e466ad984fa24619312f87e42543a46/sim/SIMULATOR.md)
- [Behörigheter för Chromium-tillägg](https://developer.chrome.com/docs/extensions/develop/concepts/declare-permissions)


### Ligans strukturerade nät i registrerade träningsmatcher

Starta den lokala motorn med `--official-training`. Sätt `CHAMPIONS_STRUCTURED_RUN` till ligans lokala körmapp
med `state.json` och `CHAMPIONS_STRUCTURED_PYTHON` till Python-miljön med PyTorch. Motorn laddar den regerande
sparpunkten första gången läget används och håller den fryst tills motorn startas om.

Öppna en orankad Reg M-D-direktutmaning där motståndaren känner till boten. Markera **Använd ligans nät och spara
matchdata för träning** och klicka på **Spela som bot** på botens sida. Öppna ett eget Chrome-fönster och en egen
sidopanel för varje parallell match. Motorn kan analysera upp till fyra begäranden samtidigt. Välj **Pausa** i samma
panel för att stoppa dess match. Start och köning av matcher görs i Showdown av användaren.

Boten rankar lagliga val med ligans policyhuvud när den egna begäran och den offentliga historiken kan
rekonstrueras. Vid matchslut sparas kodade beslut som följts av en ny begäran och matchens utfall, utan råa
matchloggar eller spelarnamn. Ligan läser posterna i `priority-matches/` vid nästa datainsamling.
En insamlad position kan användas upp till tre gånger per generation. Tillägget får som mest stå för en
fjärdedel av träningspositionerna efter omsampling. Utvärderingsmatcherna använder fortfarande sina egna data.

### Modellval i sidopanelen

Modellmenyn läser den lokala serverns katalog. Den sparar valet av modellfamilj
i tillägget. Ett pågående pass behåller familjen och varje ny analys läser dess
aktuella version. Regerande liganät följer best i ligans state.json.

Den lokala servern söker CTS PPO, openVGCengine och Nolelle BC under
träningsprojektets runs-mapp. CHAMPIONS_MODEL_ROOT kan ange en annan coachrot.
För att lägga in en egen kompatibel policyfamilj, lägg färdigskrivna
model-N.pt i runs/plugin-models/<familj>/ i coachroten. Använd ett familjenamn
med gemener, siffror och bindestreck. Den högsta generationen i varje familj
visas. Publicera en färdig fil med atomiskt namnbyte från en temporär fil.
Checkpoints behöver stöd i coachrotens tools/train-elite.py. En annan
modellarkitektur behöver en inference-adapter för sin observation och sina val.

openVGCengine använder sin CTS-policy och offentlig matchhistorik även om ett
öppet lagblad finns. Nolelle BC använder CTS PPO för lagval och sin egen policy
för drag och byten. Panelen visar vilken modell som gav rådet.
