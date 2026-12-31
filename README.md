# Pokémon Solver för Showdown

Spela Reg M-D-dubblar med slutna lagblad. Chrome-tillägget skickar den egna begäran och den offentliga matchloggen till en lokal server. Den medföljande spelaren använder två egna nät för lagval och drag. Den kör på CPU och kräver inget konto på en extern AI-tjänst.

## Kom igång i Windows

1. Installera [Node.js LTS med npm](https://nodejs.org/) och [Python 3.13 för Windows x64](https://www.python.org/downloads/windows/) med Python Launcher.
2. Välj **Code → Download ZIP** på GitHub och packa upp hela mappen på en skrivbar plats, gärna med kort sökväg.
3. Dubbelklicka på **Starta-boten.cmd**. Första gången hämtas Bun, CPU-versionen av PyTorch, NumPy, Showdown och publik Smogon-statistik. Installationen kan ta flera minuter. Låt fönstret vara öppet när servern lyssnar på [127.0.0.1:48731](http://127.0.0.1:48731/models).
4. Öppna `chrome://extensions`, aktivera utvecklarläge och välj **Läs in okomprimerat tillägg**. Välj mappen `champions-showdown-local/extension`.
5. Öppna en Reg M-D-match i Showdown och klicka på tillägget. Välj **Auto** och sedan **Lös** för ett förslag. **Spela som bot** skickar val till matchen. Använd bara automatiken när spelvillkoren tillåter det och motståndaren samtycker. Startaren ansluter aldrig till en match.

Stäng servern med Ctrl+C. Starta nästa gång med samma fil. Om porten redan används, stäng den tidigare servern först. Efter uppdatering behöver du starta om servern och ladda om tillägget. Startfilen gör inga ändringar i din Chrome-profil.

## Vad rankningen betyder

Lokal Elo anger relativ spelstyrka i en sluten testserie. 1 000 är gruppens medelvärde. Varje modell möter varje annan på 32 spegelpar. I ett par får båda modellerna spela båda sidorna med samma lag och frö. Vi skattar alla Elo-tal samtidigt med Bradley–Terry. Därmed påverkar spelordningen inte slutresultatet. En oavgjord match ger en halv poäng.

95 % KI för Elo bygger på omsampling av hela spegelpar inom varje omgång. Vi bedömer ledningen separat med simultana intervall för skillnader i matchpoäng över alla modellpar. En osäker etta kan vara förvald. Elo gäller bara denna modellpool och har ingen direkt koppling till Showdowns ladder.

Enbart den främst placerade egna fristående CTS-policyn och dess lagvalsnät distribueras. Övriga modeller kräver lokala filer. Resultaten gäller med offentliga sethypoteser från [Smogon Chaos, november 2026](https://www.smogon.com/stats/2026-11/chaos/). M-C-statistik används som approximation i M-D. Vid misslyckad hämtning kan spelaren köras utan katalog med ändrat beteende. Kör startfilen igen för att försöka på nytt.

## Installation och integritet

Startaren använder en separat miljö i `.runtime` och installerar Showdown under `champions-coach/node_modules`. Den kör ingen träningsliga. Modellfilerna innehåller inferensvikter och nätkonfiguration. Inga matchloggar, privata lag, träningssparpunkter eller externa vikter ingår. Lokala körningar och loggar ska hållas utanför Git. För lokala experiment finns mer i [coachens dokumentation](champions-coach/README.md) och [tilläggets tekniska dokumentation](champions-showdown-local/README.md).

## Medföljande version

Q4-CTS-P4 med P4-Queue nådde 1 129,8 lokal Elo (95 % KI 1 107,5–1 153,1) och 65,66 % matchpoäng på 5 120 spegelpar. Den mötte de 80 frysta varianterna på 64 spegelpar per motståndare. Gästmodellens Elo skattas med gruppens poängtal låsta. Den har högst uppmätt Elo bland de granskade egna spelarna. Det är ingen garanti för att den slår varje annan modell. Mätningen gäller CTS med maxval utan trädsökning. Den tidigare spelaren S27-Search med P2 fick 1 100,4 Elo i grundserien.

Om motståndarens faktiska öppna lagblad finns före första turen används det vid lagval och drag. En delningsfråga eller ett eget lagblad aktiverar inte OTS. Detta är experimentellt. CTS-rankningen gäller inte OTS. Den separata OTS-piloten ersätter inte den medföljande spelaren.

## Lokala forskningsjobb

Spelaren ovan behöver inga träningsdata. Forskningsverktygen kräver lokala, hashkontrollerade modellfiler och matchscheman som inte ingår i distributionen. Kör från `champions-coach`. Kön kräver Windows. Lägg till pass med `python tools/training_queue.py add --mode OTS --seed 811573 --count 64 --offset 160`. Använd ett nytt frö per pass och ange eventuellt `--parent 1` för att fortsätta ett färdigt pass i samma läge. Alternativet `--mode CTS` ger slutna lagblad.

Starta en arbetare med `python tools/training_queue.py work --device cuda`. Den kör tills kön är tom eller stoppas. Använd `status`, `pause` och `resume` för att följa, pausa och fortsätta. Insamlingen sparas per 16 matcher. En avbruten optimering börjar om från förälderns vikter på samma insamlade data. Efter fel, kontrollera jobbets run.log, rätta orsaken, kör `retry --id 2` med rätt nummer och starta arbetaren igen.

För nya kompatibla CTS-modeller kör `python tools/elo_guest.py MODELLNAMN` mot den frysta referensgruppen. För OTS används ett separat speglat test. Varken kö eller test byter spelmodell automatiskt.

## Licens

Projektets egen kod, dokumentation och egna distribuerade modellvikter omfattas av [MIT + NO CLAUDE (MITNC-1.0)](LICENSE). Externa beroenden, data, matchunderlag, kataloginnehåll från tredje part och Pokémon-relaterade namn, varumärken och andra tredjepartsrättigheter omfattas inte av licensen och behåller sina respektive villkor.
