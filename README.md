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
