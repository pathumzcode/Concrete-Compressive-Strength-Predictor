(function () {
  var t = localStorage.getItem('cs_theme');
  if (t === 'dark') {
    document.documentElement.setAttribute('data-theme', 'dark');
  }
})();
