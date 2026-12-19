function preferredMerchLanguage(supportedLanguages){
  const savedLanguage=localStorage.getItem("kousuke-language");
  if(supportedLanguages.has(savedLanguage))return savedLanguage;
  function matchBrowserLanguage(tag){
    const parts=String(tag).toLowerCase().split("-");
    if(parts[0]==="zh")return parts.includes("hant")||(!parts.includes("hans")&&parts.some(part=>["tw","hk","mo"].includes(part)))?"zh-Hant":"zh-Hans";
    return supportedLanguages.has(parts[0])?parts[0]:null;
  }
  return (navigator.languages?.length?navigator.languages:[navigator.language]).map(matchBrowserLanguage).find(language=>supportedLanguages.has(language))||"en";
}
const languagePicker=document.querySelector("#language");
if(languagePicker){
  languagePicker.value=preferredMerchLanguage(new Set([...languagePicker.options].map(option=>option.value)));
  languagePicker.addEventListener("change",()=>{localStorage.setItem("kousuke-language",languagePicker.value);window.dispatchEvent(new CustomEvent("kousuke:language",{detail:{language:languagePicker.value}}))});
  queueMicrotask(()=>window.dispatchEvent(new CustomEvent("kousuke:language",{detail:{language:languagePicker.value}})));
}

const menuToggle=document.querySelector(".menu-toggle"),mobileNavigation=document.querySelector(".site-header nav");
function closeMobileMenu(){if(!menuToggle||!mobileNavigation)return;menuToggle.setAttribute("aria-expanded","false");menuToggle.setAttribute("aria-label","Open menu");mobileNavigation.classList.remove("is-open")}
if(menuToggle&&mobileNavigation){
  menuToggle.addEventListener("click",event=>{event.stopPropagation();const opening=menuToggle.getAttribute("aria-expanded")!=="true";menuToggle.setAttribute("aria-expanded",String(opening));menuToggle.setAttribute("aria-label",opening?"Close menu":"Open menu");mobileNavigation.classList.toggle("is-open",opening)});
  mobileNavigation.addEventListener("click",event=>{if(event.target.closest("a"))closeMobileMenu()});
  document.addEventListener("click",event=>{if(!event.target.closest(".site-header"))closeMobileMenu()});
  document.addEventListener("keydown",event=>{if(event.key==="Escape")closeMobileMenu()});
  window.addEventListener("resize",()=>{if(window.innerWidth>900)closeMobileMenu()});
}
