type Callout = [title: string, firstLine: string, ...lines: string[]];

// Each body string is one line in the SVG, so reflow translations to fit the callout boxes.
const en = {
  appMenu: ['App menu', 'Projects, Models, Nodes, Fonts, Users,', 'Queue, Widgets, Settings and help'],
  projects: ['Project switcher', 'Switch, rename, export or close projects', 'Ctrl+P / ⌘P'],
  presets: [
    'Layout preset tabs',
    'Click to switch layouts. A dot means unsaved',
    'changes. The arrow opens the preset menu.',
  ],
  savePreset: ['Save as new preset', 'Save the current arrangement as a preset'],
  invoke: [
    'Invoke controls',
    'Iterations, the Invoke button, and routing',
    'for where settings come from and results go',
  ],
  leftRail: ['Left rail', 'One icon per panel. Click to show it.', 'Click the active icon to collapse it.'],
  rightRail: ['Right rail', 'One icon per panel. Click to show it.', 'Click the active icon to collapse it.'],
  railMenu: ['Rail menu (…)', 'Add panels to this rail or remove them'],
  leftPanel: ['Left panel', 'Shows the selected left-rail panel'],
  rightPanel: ['Right panel', 'Shows the selected right-rail panel'],
  resize: ['Resize handle', 'Drag to resize the panel. Drag past', 'its minimum to collapse it.'],
  center: ['Center panel', 'The main work area for Preview, Canvas,', 'Gallery, Workflow editor or Image Map'],
  centerMenu: [
    'Center view menu',
    'Switch the center view, add another,',
    'or close the current one. Z swaps in Preview.',
  ],
  floating: [
    'Floating window',
    'Preview and Image Map can float. Drag to move.',
    'Dock to panel returns it to its rail.',
  ],
  floatingSlot: [
    'Floating panel’s rail slot',
    'Marks where the floating panel came from.',
    'Click to bring it to the front.',
    'Right-click for docking options.',
  ],
  status: [
    'Status bar',
    'Server, queue, gallery, autosave and',
    'notifications. Some chips open a bottom panel.',
  ],
} satisfies Record<string, Callout>;

type DiagramCopy = Record<keyof typeof en, Callout>;

const de: DiagramCopy = {
  appMenu: ['App-Menü', 'Projects, Models, Nodes, Fonts, Users,', 'Queue, Widgets, Settings und Hilfe'],
  projects: ['Projektumschalter', 'Projekte wechseln, umbenennen,', 'exportieren oder schließen. Ctrl+P / ⌘P'],
  presets: [
    'Tabs der Layout-Presets',
    'Klicken Sie, um das Layout zu wechseln.',
    'Ein Punkt zeigt ungespeicherte Änderungen.',
    'Der Pfeil öffnet das Preset-Menü.',
  ],
  savePreset: ['Save as new preset', 'Speichert die aktuelle Anordnung als Preset'],
  invoke: [
    'Invoke-Steuerung',
    'Iterationen, die Schaltfläche Invoke und die',
    'Route, die bestimmt, woher Einstellungen',
    'kommen und wohin Ergebnisse gehen.',
  ],
  leftRail: [
    'Linke Seitenleiste',
    'Ein Symbol pro Panel. Klicken Sie darauf,',
    'um es anzuzeigen. Ein Klick auf das aktive',
    'Symbol klappt das Panel ein.',
  ],
  rightRail: [
    'Rechte Seitenleiste',
    'Ein Symbol pro Panel. Klicken Sie darauf,',
    'um es anzuzeigen. Ein Klick auf das aktive',
    'Symbol klappt das Panel ein.',
  ],
  railMenu: ['Seitenleistenmenü (…)', 'Fügen Sie Panels zur Leiste hinzu', 'oder entfernen Sie sie.'],
  leftPanel: ['Linkes Panel', 'Zeigt das in der linken Seitenleiste', 'ausgewählte Panel.'],
  rightPanel: ['Rechtes Panel', 'Zeigt das in der rechten Seitenleiste', 'ausgewählte Panel.'],
  resize: [
    'Größenziehpunkt',
    'Ziehen ändert die Größe des Panels.',
    'Ziehen Sie über die Mindestbreite hinaus,',
    'um es einzuklappen.',
  ],
  center: [
    'Zentrales Panel',
    'Der Hauptarbeitsbereich für Preview,',
    'Canvas, Gallery, den Workflow-Editor',
    'oder Image Map',
  ],
  centerMenu: [
    'Menü der zentralen Ansicht',
    'Wechseln Sie die zentrale Ansicht,',
    'fügen Sie eine hinzu oder schließen Sie sie.',
    'Mit Z wechseln Sie zu Preview.',
  ],
  floating: [
    'Schwebendes Fenster',
    'Preview und Image Map können schweben.',
    'Ziehen Sie das Fenster zum Verschieben.',
    'Dock to panel bringt es zurück in die Leiste.',
  ],
  floatingSlot: [
    'Platz des schwebenden Panels',
    'Das Symbol zeigt den Platz in der Leiste.',
    'Ein Klick holt das Fenster nach vorn.',
    'Ein Rechtsklick zeigt die Andockoptionen.',
  ],
  status: [
    'Statusleiste',
    'Server, Warteschlange, Galerie, automatisches',
    'Speichern und Benachrichtigungen. Einige',
    'Anzeigen öffnen unten ein Panel.',
  ],
};

const es: DiagramCopy = {
  appMenu: ['Menú de la aplicación', 'Projects, Models, Nodes, Fonts, Users,', 'Queue, Widgets, Settings y ayuda'],
  projects: ['Selector de proyectos', 'Cambia de proyecto, renómbralo,', 'expórtalo o ciérralo. Ctrl+P / ⌘P'],
  presets: [
    'Pestañas de presets de diseño',
    'Haz clic para cambiar de diseño. Un punto',
    'indica cambios sin guardar. La flecha abre',
    'el menú del preset.',
  ],
  savePreset: ['Save as new preset', 'Guarda la disposición actual como preset.'],
  invoke: [
    'Controles de Invoke',
    'Iteraciones, el botón Invoke y la ruta.',
    'La ruta indica de dónde vienen los ajustes',
    'y adónde van los resultados.',
  ],
  leftRail: [
    'Barra lateral izquierda',
    'Un icono por panel. Haz clic para mostrarlo.',
    'Haz clic en el icono activo para contraerlo.',
  ],
  rightRail: [
    'Barra lateral derecha',
    'Un icono por panel. Haz clic para mostrarlo.',
    'Haz clic en el icono activo para contraerlo.',
  ],
  railMenu: ['Menú de la barra lateral (…)', 'Añade o quita paneles de esta barra.'],
  leftPanel: ['Panel izquierdo', 'Muestra el panel elegido en la barra', 'lateral izquierda.'],
  rightPanel: ['Panel derecho', 'Muestra el panel elegido en la barra', 'lateral derecha.'],
  resize: [
    'Control de redimensionado',
    'Arrastra para cambiar el ancho del panel.',
    'Para contraerlo, arrastra más allá del',
    'ancho mínimo.',
  ],
  center: [
    'Panel central',
    'La zona de trabajo para Preview, Canvas,',
    'Gallery, el editor de workflows o Image Map',
  ],
  centerMenu: [
    'Menú de vistas centrales',
    'Cambia la vista central, añade otra',
    'o cierra la actual. Pulsa Z para ver Preview.',
  ],
  floating: [
    'Ventana flotante',
    'Preview e Image Map pueden flotar.',
    'Arrastra la ventana para moverla. Usa Dock to',
    'panel para devolverla a su barra lateral.',
  ],
  floatingSlot: [
    'Hueco del panel flotante',
    'Marca de dónde salió el panel flotante.',
    'Haz clic para traer la ventana al frente.',
    'Haz clic derecho para ver cómo acoplarla.',
  ],
  status: [
    'Barra de estado',
    'Servidor, cola, galería, guardado automático',
    'y notificaciones. Algunos indicadores abren',
    'un panel inferior.',
  ],
};

const fr: DiagramCopy = {
  appMenu: ["Menu de l'application", 'Projects, Models, Nodes, Fonts, Users,', "Queue, Widgets, Settings et l'aide"],
  projects: ['Sélecteur de projet', 'Changez, renommez, exportez ou fermez', 'les projets. Ctrl+P / ⌘P'],
  presets: [
    'Onglets des presets de disposition',
    'Cliquez pour changer. Un point : non enregistré.',
    'La flèche ouvre le menu des presets.',
  ],
  savePreset: ['Save as new preset', 'Enregistre la disposition actuelle comme preset.'],
  invoke: [
    'Commandes Invoke',
    "Itérations, bouton Invoke et routage de l'origine",
    'des réglages et de la destination des résultats.',
  ],
  leftRail: [
    'Barre latérale gauche',
    "Une icône par panneau. Cliquez pour l'afficher.",
    "Cliquez sur l'icône active pour le replier.",
  ],
  rightRail: [
    'Barre latérale droite',
    "Une icône par panneau. Cliquez pour l'afficher.",
    "Cliquez sur l'icône active pour le replier.",
  ],
  railMenu: ['Menu de la barre latérale (…)', 'Ajoutez ou retirez des panneaux de cette barre.'],
  leftPanel: ['Panneau gauche', 'Affiche le panneau choisi dans la barre gauche'],
  rightPanel: ['Panneau droit', 'Affiche le panneau choisi dans la barre droite'],
  resize: [
    'Poignée de redimensionnement',
    'Faites glisser pour redimensionner le panneau.',
    'Au-delà du minimum, il se replie.',
  ],
  center: [
    'Panneau central',
    'Zone de travail principale pour Preview, Canvas,',
    'Gallery, Workflow editor ou Image Map',
  ],
  centerMenu: [
    'Menu de la vue centrale',
    'Changez de vue centrale, ajoutez-en une autre',
    "ou fermez l'actuelle. Z active Preview.",
  ],
  floating: [
    'Fenêtre flottante',
    'Preview et Image Map peuvent flotter.',
    'Glissez pour déplacer. Dock to panel la range.',
  ],
  floatingSlot: [
    'Emplacement du panneau flottant dans la barre',
    "Indique d'où vient le panneau flottant.",
    'Cliquez pour le passer au premier plan.',
    "Clic droit pour les options d'ancrage.",
  ],
  status: [
    "Barre d'état",
    "Serveur, file d'attente, galerie, enregistrement",
    'auto et notifications. Certains ouvrent un panneau.',
  ],
};

const hi: DiagramCopy = {
  appMenu: ['ऐप मेनू', 'Projects, Models, Nodes, Fonts, Users,', 'Queue, Widgets, Settings और मदद'],
  projects: ['प्रोजेक्ट स्विचर', 'प्रोजेक्ट बदलें, उनका नाम बदलें,', 'एक्सपोर्ट करें या बंद करें। Ctrl+P / ⌘P'],
  presets: [
    'लेआउट प्रीसेट टैब',
    'लेआउट बदलने के लिए क्लिक करें। बिंदु उन बदलावों का',
    'संकेत है जो अभी सेव नहीं हुए हैं। तीर से प्रीसेट मेनू खुलता है।',
  ],
  savePreset: ['Save as new preset', 'मौजूदा लेआउट को नए प्रीसेट के तौर पर सेव करें।'],
  invoke: [
    'Invoke के कंट्रोल',
    'इटरेशन की संख्या, Invoke बटन और रूटिंग।',
    'रूटिंग तय करती है कि सेटिंग कहाँ से',
    'आएँगी और नतीजे कहाँ जाएँगे।',
  ],
  leftRail: [
    'बाईं रेल',
    'हर पैनल का एक आइकन है। पैनल दिखाने के लिए',
    'आइकन पर क्लिक करें। सक्रिय आइकन पर क्लिक करके',
    'पैनल समेटें।',
  ],
  rightRail: [
    'दाईं रेल',
    'हर पैनल का एक आइकन है। पैनल दिखाने के लिए',
    'आइकन पर क्लिक करें। सक्रिय आइकन पर क्लिक करके',
    'पैनल समेटें।',
  ],
  railMenu: ['रेल मेनू (…)', 'इस रेल में पैनल जोड़ें या हटाएँ।'],
  leftPanel: ['बायाँ पैनल', 'बाईं रेल से चुना गया पैनल दिखाता है।'],
  rightPanel: ['दायाँ पैनल', 'दाईं रेल से चुना गया पैनल दिखाता है।'],
  resize: [
    'आकार बदलने का हैंडल',
    'पैनल का आकार बदलने के लिए खींचें।',
    'इसे समेटने के लिए न्यूनतम चौड़ाई से आगे खींचें।',
  ],
  center: [
    'केंद्रीय पैनल',
    'मुख्य कार्य क्षेत्र में Preview, Canvas, Gallery,',
    'Workflow editor या Image Map दिखता है।',
  ],
  centerMenu: [
    'केंद्रीय व्यू का मेनू',
    'केंद्रीय व्यू बदलें, नया व्यू जोड़ें या मौजूदा व्यू बंद करें।',
    'Preview दिखाने के लिए Z दबाएँ।',
  ],
  floating: [
    'फ़्लोटिंग विंडो',
    'Preview और Image Map को अलग विंडो में खोल सकते हैं।',
    'विंडो को खींचकर ले जाएँ। Dock to panel उसे वापस',
    'उसकी रेल में रखता है।',
  ],
  floatingSlot: [
    'रेल में फ़्लोटिंग पैनल की जगह',
    'दिखाता है कि फ़्लोटिंग पैनल कहाँ से आया।',
    'विंडो को सामने लाने के लिए क्लिक करें।',
    'डॉक करने के विकल्पों के लिए राइट-क्लिक करें।',
  ],
  status: [
    'स्टेटस बार',
    'सर्वर, क्यू, गैलरी, ऑटोसेव और सूचनाएँ।',
    'कुछ संकेतक नीचे एक पैनल खोलते हैं।',
  ],
};

export const calloutCopy = { en, de, es, hi, fr };
